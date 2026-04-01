#!/usr/bin/env python3
"""photobook_collage.py

Command-line tool to lay out photos onto 11x14 inch pages (300 DPI) in an
overlapping collage style, avoiding face occlusion.

Grid Unit System
----------------
All layout calculations use a discrete grid system where:
- 1 grid unit = 0.25 inches (GRID_INCHES constant in rect.py)
- Page dimensions: 14" x 11" = 56 x 44 grid units
- Layout photo border: 0" (planning uses inner image bounds only)
- Page margin (live area inset): 0.5" = 2 grid units
- Face safety margin: 0.5" = 2 grid units

Photo sizes are computed in pixels, then converted to grid units using ceiling
to create a bounding box. This means:
- The grid-based bounding box may be slightly larger than the actual photo
- At render time, photos are drawn at their exact pixel dimensions
- Edge alignment: when a photo's grid box touches the page boundary (right or
  bottom edge), the actual photo is shifted to align its edge with the page
  edge, avoiding gaps from the bounding box approximation

Key behaviors (as requested):
- Page size fixed at 11x14 inches.
- Layout grid: 0.25 inch (1 grid unit).
- Border (white margin) around each photo is render-only, default 1/16 inch.
- Face safety:
  - Faces must stay at least 0.5 inch (2 grid units) inside the page edge.
  - Higher-z photos must stay at least 0.5 inch away from faces of lower-z photos.
- Photo sizing:
  - Keep original aspect ratio.
  - Set short side target (inches) based on number of detected faces:
      0 or 1 face -> 3 inches (12 grid units)
      2 faces     -> 4 inches (16 grid units)
      3+ faces    -> 5 inches (20 grid units)
  - Never upscale smaller images.
  - If extreme aspect ratio causes oversize, downscale further to fit the page.
  - User can apply an extra downscale via --scale (margin stays constant).
- Overlap:
  - --overlap (default 40%) limits how much of any photo (its *inner* image area)
    may be covered by higher-z photos (counted approximately via rectangle overlap
    in grid units squared).
  - Faceless photos use a stricter 8% limit (20% of 40%) to preserve visibility.
- Rough chronological ordering:
  - Uses EXIF datetime when available, else file mtime.
  - Reordering within a day is allowed as a packing heuristic.
- Parallelization:
  - EXIF metadata reading is multithreaded.
- Layout planning runs per-page using lower-bound prefixing on remaining photos,
  then solves explicit day windows with optional frontier expansion and logs.
- Single-page optimization balances coverage and edge/contact alignment.

Coordinate Systems
------------------
- Grid coordinates: integers, origin at page top-left (0,0)
- Positive x goes right, positive y goes down
- GridRect stores (x, y, w, h) where (x,y) is top-left corner
- Placement.outer: the bounding box including white margin (grid units)
- Placement.inner: the actual photo area without margin (grid units)
- Placement.inner_w_px, inner_h_px: actual pixel dimensions for rendering

Rendering Edge Alignment
------------------------
When a photo's grid-snapped outer rect touches the right (x2 == page_w_grid) or
bottom (y2 == page_h_grid) page boundary, compute_render_offset() returns a
positive pixel offset. This shifts the actual photo so its edge aligns with the
page edge rather than leaving a gap from ceiling rounding.

Face detection backend:
- Default uses InsightFace FaceAnalysis on ONNX Runtime (GPU if available).
  Note: InsightFace auto-downloaded pretrained models are licensed for
  non-commercial research only per InsightFace package documentation.

Outputs:
- JPG pages (fast iteration, GPU-accelerated with nvjpeg)
- PDF (final) via ReportLab

Tip: For dependency installation from the inline metadata block, use a runner
that supports PEP 723 (e.g. uv). PEP 723 spec: https://peps.python.org/pep-0723/

"""

from __future__ import annotations

# Suppress ONNX Runtime C++ level logs (must be set before onnxruntime is imported)
import os

os.environ["ORT_LOG_LEVEL"] = "3"  # 3 = ERROR, 4 = FATAL

import argparse
import math
from dataclasses import dataclass, field, replace
import datetime as dt
import json
import time
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Optional

from tqdm import tqdm as _tqdm

from photobook.photo import Photo
from photobook import faces
from photobook.rect import (
    GridRect,
    Rect,
    grid_to_pixels,
    inches_to_grid,
    inches_to_grid_ceil,
)


_TQDM_ENABLED = True
REFLOW_TARGET_COVERAGE = 1.0


def set_tqdm_enabled(enabled: bool) -> None:
    global _TQDM_ENABLED
    _TQDM_ENABLED = bool(enabled)


def tqdm(*args, **kwargs):
    if "disable" not in kwargs:
        kwargs["disable"] = not _TQDM_ENABLED
    return _tqdm(*args, **kwargs)


# --------------------------- Geometry helpers ---------------------------


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def rect_intersects_or_touches(a: Rect, b: Rect) -> bool:
    return not (a.x2 < b.x or b.x2 < a.x or a.y2 < b.y or b.y2 < a.y)


def _iter_rect_cells(rect: GridRect) -> set[tuple[int, int]]:
    """Return all grid cells covered by a rectangle."""
    return {
        (x, y)
        for y in range(rect.y, rect.y2)
        for x in range(rect.x, rect.x2)
    }


def _covered_grid_cells_for_page(page: PageLayout, cfg: Config) -> set[tuple[int, int]]:
    """Return covered grid cells in live area (inner-union only)."""

    live_rect = GridRect(
        cfg.page_margin_grid,
        cfg.page_margin_grid,
        cfg.page_w_grid - 2 * cfg.page_margin_grid,
        cfg.page_h_grid - 2 * cfg.page_margin_grid,
    )

    covered_cells: set[tuple[int, int]] = set()
    for pl in page.placements:
        inner = pl.inner.intersection(live_rect)
        if inner is not None:
            covered_cells.update(_iter_rect_cells(inner))
    return covered_cells


def natural_sort_key(s: str) -> list[Any]:
    """Key for natural sorting (e.g., '2' before '10')."""
    return [
        int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)
    ]


def _format_page_number_spans(page_numbers: Iterable[int]) -> str:
    nums = sorted(set(page_numbers))
    if not nums:
        return "none"

    spans: list[str] = []
    start = nums[0]
    end = nums[0]
    for page_no in nums[1:]:
        if page_no == end + 1:
            end = page_no
            continue
        spans.append(f"{start}-{end}" if start != end else str(start))
        start = end = page_no
    spans.append(f"{start}-{end}" if start != end else str(start))
    return ",".join(spans)


def _sort_photos(photos: list[Photo]) -> list[Photo]:
    """Consistent sort key: chronological with filename tiebreak."""
    return sorted(
        photos,
        key=lambda m: (m.capture_dt, natural_sort_key(Path(m.path).name)),
    )


# --------------------------- Data model ---------------------------


@dataclass
class Config:
    page_w_in: float = 14.0
    page_h_in: float = 11.0
    dpi: int = 300
    grid_in: float = 0.25  # Reference: 1 grid unit = 0.25 inches

    # Render-only photo border (white margin around each photo)
    margin_in: float = 0.0625

    # Blank page margin (kept clear; photos may extend under it and be cropped)
    page_margin_in: float = 0.5

    # Placement space extends beyond the physical page by this amount on each side.
    # With a 0.25" grid, 1.0" adds 4 grid cells of off-page space on each edge.
    off_page_margin_in: float = 1.0

    face_safe_in: float = 0.25
    bleed_in: float = 0.5
    overlap_max: float = 0.40
    scale: float = 1.0
    page_time: float = 1.0

    # debug overlays
    debug_ascii: bool = False
    debug_overlay: bool = False
    render: bool = True
    checkpoint_dir: Path | None = None

    # ---------------------------
    # Grid unit equivalents (computed from inch values)
    # ---------------------------
    @property
    def page_w_grid(self) -> int:
        """Page width in grid units."""
        return inches_to_grid(self.page_w_in)

    @property
    def page_h_grid(self) -> int:
        """Page height in grid units."""
        return inches_to_grid(self.page_h_in)

    @property
    def margin_grid(self) -> int:
        """Layout border in grid units. Planning keeps this fixed at zero."""
        return 0

    @property
    def page_margin_grid(self) -> int:
        """Page margin in grid units (0.5" = 2 grid units)."""
        return inches_to_grid(self.page_margin_in)

    @property
    def face_safe_grid(self) -> int:
        """Face safety margin in grid units (0.5" = 2 grid units)."""
        return inches_to_grid(self.face_safe_in)

    @property
    def off_page_margin_grid(self) -> int:
        """Off-page margin in grid units (1.0" = 4 grid units)."""
        return inches_to_grid(self.off_page_margin_in)


@dataclass
class Placement:
    photo_id: int
    path: str
    face_count: int
    outer: GridRect  # Outer rect in grid units (includes margin)
    inner: GridRect  # Inner rect in grid units (image area)
    face_rects_page: list[GridRect]  # Face rects in page grid coords
    face_safe_rects_page: list[GridRect]  # Face safety zones in page grid coords
    inner_area: int  # Area in grid units squared
    occluded_area_est: int = 0  # Estimated occluded area in grid units squared
    # Actual pixel dimensions for rendering (may be smaller than grid-based dims)
    inner_w_px: int = 0
    inner_h_px: int = 0
    # Hero crop info (in original pixels, 0 = no crop)
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0


@dataclass
class PageLayout:
    placements: list[Placement]


@dataclass
class _JsonlArtifactState:
    kind: str
    header: dict[str, Any]
    page_records: list[dict[str, Any]]
    complete_record: dict[str, Any] | None


# --------------------------- EXIF / metadata ---------------------------


SUPPORTED_EXTS = {".jpg", ".jpeg"}


def discover_images(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in input_dir.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext and ext not in SUPPORTED_EXTS:
            print(f"Warning: Skipping non-JPG file: {p}", file=sys.stderr)
            continue
        if ext in SUPPORTED_EXTS:
            files.append(p)
    files.sort(key=lambda p: natural_sort_key(str(p)))
    return files


# --------------------------- Cache Helpers ---------------------------


def load_cache(cache_path: Path) -> tuple[dict[str, Any], float]:
    """Returns (cache_dict, cache_mtime). mtime is 0.0 if file doesn't exist."""
    if not cache_path.exists():
        return {"version": 1, "records": {}}, 0.0
    data = json.loads(cache_path.read_text("utf-8"))
    return data, cache_path.stat().st_mtime


def save_cache(cache_path: Path, data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(data, indent=2, sort_keys=True)
    if cache_path.exists() and cache_path.read_text("utf-8") == rendered:
        return
    cache_path.write_text(rendered, "utf-8")


# --------------------------- Layout planning (multiprocessing) ---------------------------


@dataclass
class PageState:
    cfg: Config
    placements: list[Placement] = field(default_factory=list)

    def page_rect(self) -> GridRect:
        """Return the physical page rectangle in grid units."""
        return GridRect(0, 0, self.cfg.page_w_grid, self.cfg.page_h_grid)

    def candidate_rect(self) -> GridRect:
        """Return the candidate placement area (extends beyond page) in grid units."""
        m = self.cfg.off_page_margin_grid
        return GridRect(
            -m,
            -m,
            self.cfg.page_w_grid + 2 * m,
            self.cfg.page_h_grid + 2 * m,
        )

    def live_rect(self) -> GridRect:
        """Return the live area (inside page margins) in grid units."""
        m = self.cfg.page_margin_grid
        w = self.cfg.page_w_grid - 2 * m
        h = self.cfg.page_h_grid - 2 * m
        return GridRect(m, m, w, h)


def _placement_valid(
    photo: Photo,
    page: PageState,
    x: int,
    y: int,
    ignore_photo_id: Optional[int] = None,
    return_reason: bool = False,
    *,
    relax_faceless_overlap: bool = False,
) -> Optional[Placement] | tuple[None, str]:
    """Check if placing photo at grid position (x, y) is valid.

    Args:
        photo: Photo to place
        page: Current page state
        x: Grid x coordinate for outer rect top-left
        y: Grid y coordinate for outer rect top-left
        return_reason: If True, return (None, reason_string) on failure.

    Returns:
        Placement if valid, None (or (None, reason)) otherwise
    """
    cfg = page.cfg
    live = page.live_rect()
    page_bounds = page.page_rect()

    outer = GridRect(x, y, photo.outer_w_grid, photo.outer_h_grid)
    inner = GridRect(x, y, photo.inner_w_grid, photo.inner_h_grid)

    def fail(msg: str):
        return (None, msg) if return_reason else None

    # Must intersect the live area at least a bit (page margin stays blank)
    if inner.intersection_area(live) <= 0:
        return fail(f"Inner {inner} does not intersect live area {live}")

    # Cropping by the page margin/frame counts against overlap_max.
    # If no faces, we are more conservative about what can be covered.
    overlap_allowed = cfg.overlap_max
    if photo.face_count == 0 and not relax_faceless_overlap:
        overlap_allowed *= 0.2

    # Constraint 1: Visibility in live area (cropping by page boundaries)
    # Ensure at least (1 - overlap_allowed) of the inner area remains visible in the live area.
    inner_area = inner.area
    visible_inner = inner.intersection_area(live)
    min_visible = int((1.0 - overlap_allowed) * inner_area)
    if visible_inner < min_visible:
        return fail(
            f"Insufficient visibility (cropped by page): {visible_inner} grid units visible, "
            f"minimum required {min_visible} (allowed overlap {overlap_allowed:.1%})"
        )

    # Faces of this photo must remain safely within page
    face_rects_page: list[GridRect] = []
    face_safe: list[GridRect] = []
    for i_f, fr in enumerate(photo.face_rects_grid):
        # Face rect in page coordinates
        r = GridRect(inner.x + fr.x, inner.y + fr.y, fr.w, fr.h)
        # Face safe zone expanded by face_safe_grid
        rs = r.expanded(cfg.face_safe_grid)
        if not rs.contained_in(page_bounds):
            return fail(
                f"Face {i_f} safe zone {rs} extends beyond page bounds {page_bounds}"
            )
        face_rects_page.append(r)
        face_safe.append(rs)

    # New photo (higher-z) must not cover existing faces or their safe zones.
    for pl in page.placements:
        if pl.photo_id == ignore_photo_id:
            continue

        # If X.outer intersects Y.inner, we check against Y's core face rects.
        if inner.intersects(pl.inner):
            for i_f, fr_page in enumerate(pl.face_rects_page):
                if inner.intersects(fr_page):
                    return fail(
                        f"Inner {inner} occludes face {i_f} of existing photo {pl.path}"
                    )

        # Check against safety expansion zones of existing photos.
        for i_f, rs in enumerate(pl.face_safe_rects_page):
            if inner.intersects(rs):
                return fail(
                    f"Inner {inner} violates safety zone of face {i_f} of photo {pl.path}"
                )

    # Constraint 2: Occlusion by other photos
    # Overlap limit: new outer may cover existing inner, but not too much.
    for pl in page.placements:
        if pl.photo_id == ignore_photo_id:
            continue
        add_cov = inner.intersection_area(pl.inner)
        overlap_allowed_existing = cfg.overlap_max
        if pl.face_count == 0 and not relax_faceless_overlap:
            overlap_allowed_existing *= 0.2
        max_occlude = int(overlap_allowed_existing * pl.inner_area)
        if (pl.occluded_area_est + add_cov) > max_occlude:
            return fail(
                f"Occlusion limit (by other photos) exceeded for {pl.path}: "
                f"{(pl.occluded_area_est + add_cov)} / {pl.inner_area} "
                f"(max allowed {max_occlude})"
            )

    # Valid; build placement
    placement = Placement(
        photo_id=photo.id,
        path=photo.path,
        face_count=photo.face_count,
        outer=outer,
        inner=inner,
        face_rects_page=face_rects_page,
        face_safe_rects_page=face_safe,
        inner_area=inner_area,
        occluded_area_est=0,
        inner_w_px=photo.inner_w_px,
        inner_h_px=photo.inner_h_px,
    )
    return placement


def add_placement_to_page(page: PageState, placement: Placement) -> None:
    # Update occluded area for existing placements (in grid units squared)
    for pl in page.placements:
        add_cov = placement.inner.intersection_area(pl.inner)
        pl.occluded_area_est += add_cov

    page.placements.append(placement)


@dataclass
class _LiveIntersectionResult:
    ix_start: Any
    iy_start: Any
    ix_end: Any
    iy_end: Any
    area_outside: Any


def _only_enforce_if(constraint: Any, active_lit: Any | None) -> None:
    if active_lit is None:
        return
    constraint.OnlyEnforceIf(active_lit)


def _add_live_intersection_and_area_outside(
    model: Any,
    *,
    x_var: Any,
    y_var: Any,
    inner_w: int,
    inner_h: int,
    page_w: int,
    page_h: int,
    page_margin: int,
    name_suffix: str,
    active_lit: Any | None = None,
) -> _LiveIntersectionResult:
    live_x1, live_y1 = page_margin, page_margin
    live_x2, live_y2 = page_w - page_margin, page_h - page_margin

    _only_enforce_if(model.Add(x_var < live_x2), active_lit)
    _only_enforce_if(model.Add(x_var + inner_w > live_x1), active_lit)
    _only_enforce_if(model.Add(y_var < live_y2), active_lit)
    _only_enforce_if(model.Add(y_var + inner_h > live_y1), active_lit)

    ix_start = x_var
    iy_start = y_var
    ix_end = ix_start + inner_w
    iy_end = iy_start + inner_h
    inner_area = inner_w * inner_h

    v_x_start = model.NewIntVar(live_x1, live_x2, f"vx_s_{name_suffix}")
    v_x_end = model.NewIntVar(live_x1, live_x2, f"vx_e_{name_suffix}")
    v_y_start = model.NewIntVar(live_y1, live_y2, f"vy_s_{name_suffix}")
    v_y_end = model.NewIntVar(live_y1, live_y2, f"vy_e_{name_suffix}")

    model.AddMaxEquality(v_x_start, [live_x1, ix_start])
    model.AddMinEquality(v_x_end, [live_x2, ix_start + inner_w])
    model.AddMaxEquality(v_y_start, [live_y1, iy_start])
    model.AddMinEquality(v_y_end, [live_y2, iy_start + inner_h])

    v_w = model.NewIntVar(0, inner_w, f"vw_{name_suffix}")
    v_h = model.NewIntVar(0, inner_h, f"vh_{name_suffix}")
    model.Add(v_w == v_x_end - v_x_start)
    model.Add(v_h == v_y_end - v_y_start)

    v_area = model.NewIntVar(0, inner_area, f"va_{name_suffix}")
    model.AddMultiplicationEquality(v_area, [v_w, v_h])
    area_outside = model.NewIntVar(0, inner_area, f"out_area_{name_suffix}")
    model.Add(area_outside == inner_area - v_area)

    return _LiveIntersectionResult(
        ix_start=ix_start,
        iy_start=iy_start,
        ix_end=ix_end,
        iy_end=iy_end,
        area_outside=area_outside,
    )


def _add_face_safe_bounds(
    model: Any,
    *,
    ix_start: Any,
    iy_start: Any,
    face_rects_grid: list[GridRect],
    face_safe_grid: int,
    page_w: int,
    page_h: int,
    active_lit: Any | None = None,
) -> None:
    for fr in face_rects_grid:
        _only_enforce_if(model.Add(ix_start + fr.x - face_safe_grid >= 0), active_lit)
        _only_enforce_if(
            model.Add(ix_start + fr.x + fr.w + face_safe_grid <= page_w), active_lit
        )
        _only_enforce_if(model.Add(iy_start + fr.y - face_safe_grid >= 0), active_lit)
        _only_enforce_if(
            model.Add(iy_start + fr.y + fr.h + face_safe_grid <= page_h), active_lit
        )


def _add_pairwise_ij_area(
    model: Any,
    *,
    ix_start: Any,
    iy_start: Any,
    i_inner_w: int,
    i_inner_h: int,
    jx_start: Any,
    jy_start: Any,
    j_inner_w: int,
    j_inner_h: int,
    m: int,
    page_w: int,
    page_h: int,
    name_suffix: str,
    active_lit: Any | None = None,
) -> Any:
    ij_x_start = model.NewIntVar(-m, page_w + m, f"ijx_s_{name_suffix}")
    ij_x_end = model.NewIntVar(-m, page_w + m, f"ijx_e_{name_suffix}")
    ij_y_start = model.NewIntVar(-m, page_h + m, f"ijy_s_{name_suffix}")
    ij_y_end = model.NewIntVar(-m, page_h + m, f"ijy_e_{name_suffix}")
    model.AddMaxEquality(ij_x_start, [ix_start, jx_start])
    model.AddMinEquality(ij_x_end, [ix_start + i_inner_w, jx_start + j_inner_w])
    model.AddMaxEquality(ij_y_start, [iy_start, jy_start])
    model.AddMinEquality(ij_y_end, [iy_start + i_inner_h, jy_start + j_inner_h])

    ij_w = model.NewIntVar(0, j_inner_w, f"ijw_{name_suffix}")
    ij_h = model.NewIntVar(0, j_inner_h, f"ijh_{name_suffix}")
    if active_lit is None:
        model.AddMaxEquality(ij_w, [0, ij_x_end - ij_x_start])
        model.AddMaxEquality(ij_h, [0, ij_y_end - ij_y_start])
    else:
        model.Add(ij_w == 0).OnlyEnforceIf(active_lit.Not())
        model.Add(ij_h == 0).OnlyEnforceIf(active_lit.Not())
        model.AddMaxEquality(ij_w, [0, ij_x_end - ij_x_start]).OnlyEnforceIf(active_lit)
        model.AddMaxEquality(ij_h, [0, ij_y_end - ij_y_start]).OnlyEnforceIf(active_lit)

    ij_area = model.NewIntVar(0, j_inner_w * j_inner_h, f"ija_{name_suffix}")
    model.AddMultiplicationEquality(ij_area, [ij_w, ij_h])
    return ij_area


def _add_overlap_limit_constraints(
    model: Any,
    *,
    photos: list[Photo],
    cfg: Config,
    areas_outside: list[Any],
    ij_areas: dict[tuple[int, int], Any],
    use: list[Any] | None = None,
) -> None:
    for j, photo in enumerate(photos):
        inner_area_const = photo.inner_w_grid * photo.inner_h_grid
        overlap_allowed_factor = 0.2 if photo.face_count == 0 else 1.0
        overlap_limit = int(cfg.overlap_max * overlap_allowed_factor * inner_area_const)

        outside_ct = model.Add(areas_outside[j] <= overlap_limit)
        if use is not None:
            outside_ct.OnlyEnforceIf(use[j])

        relevant_occlusions = [
            ij_areas[(i, j)] for i in range(j + 1, len(photos)) if (i, j) in ij_areas
        ]
        if not relevant_occlusions:
            continue

        total_occluded = model.NewIntVar(0, inner_area_const, f"total_occ_{j}")
        model.Add(total_occluded == sum(relevant_occlusions))
        occluded_limit_ct = model.Add(total_occluded <= overlap_limit)
        if use is not None:
            occluded_limit_ct.OnlyEnforceIf(use[j])
            model.Add(total_occluded == 0).OnlyEnforceIf(use[j].Not())


class CPSatPlacer:
    def __init__(
        self,
        photos: list[Photo],
        cfg: Config,
        max_pages: Optional[int] = None,
        pinned_photo_ids: Optional[set[int]] = None,
    ):
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            raise ImportError(
                "CP-SAT solver requires 'ortools' to be installed. "
                "Please run 'pip install ortools'."
            ) from None

        self.photos = photos
        self.cfg = cfg
        self.model = cp_model.CpModel()
        self.page_w = cfg.page_w_grid
        self.page_h = cfg.page_h_grid
        self.m = cfg.off_page_margin_grid
        self.lm = cfg.page_margin_grid
        self.pinned_photo_ids = pinned_photo_ids or set()

        # Upper bound on pages: one photo per page if not specified
        self.max_pages = max_pages if max_pages is not None else len(photos)

    def _build_page_edge_perimeter_score(self, model, x: list[Any], y: list[Any]) -> Any:
        from ortools.sat.python import cp_model

        page_w = self.page_w
        page_h = self.page_h
        def _overlap_length(start: Any, end: Any, span_limit: int, name: str) -> Any:
            # Positive overlap length with [0, span_limit] clipped.
            overlap_start = model.NewIntVar(0, span_limit, f"edge_{name}_start")
            overlap_end = model.NewIntVar(0, span_limit, f"edge_{name}_end")
            model.AddMaxEquality(overlap_start, [start, 0])
            model.AddMinEquality(overlap_end, [end, span_limit])
            raw = model.NewIntVar(-span_limit, span_limit, f"edge_{name}_raw")
            model.Add(raw == overlap_end - overlap_start)
            clipped = model.NewIntVar(0, span_limit, f"edge_{name}_len")
            model.AddMaxEquality(clipped, [0, raw])
            return clipped

        edge_lengths: list[Any] = []
        for i, photo in enumerate(self.photos):
            inner_x0 = x[i]
            inner_y0 = y[i]
            inner_x1 = inner_x0 + photo.inner_w_grid
            inner_y1 = inner_y0 + photo.inner_h_grid

            # Left edge touch condition: photo crosses x = 0
            left_starts_before = model.NewBoolVar(f"edge_left_start_{i}")
            left_ends_after = model.NewBoolVar(f"edge_left_end_{i}")
            touches_left = model.NewBoolVar(f"edge_left_{i}")
            model.Add(inner_x0 <= 0).OnlyEnforceIf(left_starts_before)
            model.Add(inner_x0 >= 1).OnlyEnforceIf(left_starts_before.Not())
            model.Add(inner_x1 >= 1).OnlyEnforceIf(left_ends_after)
            model.Add(inner_x1 <= 0).OnlyEnforceIf(left_ends_after.Not())
            model.AddBoolAnd([left_starts_before, left_ends_after]).OnlyEnforceIf(
                touches_left
            )
            model.AddBoolOr(
                [left_starts_before.Not(), left_ends_after.Not()]
            ).OnlyEnforceIf(touches_left.Not())

            left_len = _overlap_length(inner_y0, inner_y1, page_h, f"left_{i}")
            edge_left = model.NewIntVar(0, page_h, f"edge_left_len_{i}")
            model.Add(edge_left == left_len).OnlyEnforceIf(touches_left)
            model.Add(edge_left == 0).OnlyEnforceIf(touches_left.Not())
            edge_lengths.append(edge_left)

            # Right edge touch condition: photo crosses x = page_w
            right_starts_before = model.NewBoolVar(f"edge_right_start_{i}")
            right_ends_after = model.NewBoolVar(f"edge_right_end_{i}")
            touches_right = model.NewBoolVar(f"edge_right_{i}")
            model.Add(inner_x0 <= page_w - 1).OnlyEnforceIf(right_starts_before)
            model.Add(inner_x0 >= page_w).OnlyEnforceIf(right_starts_before.Not())
            model.Add(inner_x1 >= page_w).OnlyEnforceIf(right_ends_after)
            model.Add(inner_x1 <= page_w - 1).OnlyEnforceIf(right_ends_after.Not())
            model.AddBoolAnd([right_starts_before, right_ends_after]).OnlyEnforceIf(
                touches_right
            )
            model.AddBoolOr(
                [right_starts_before.Not(), right_ends_after.Not()]
            ).OnlyEnforceIf(touches_right.Not())

            right_len = _overlap_length(inner_y0, inner_y1, page_h, f"right_{i}")
            edge_right = model.NewIntVar(0, page_h, f"edge_right_len_{i}")
            model.Add(edge_right == right_len).OnlyEnforceIf(touches_right)
            model.Add(edge_right == 0).OnlyEnforceIf(touches_right.Not())
            edge_lengths.append(edge_right)

            # Top edge touch condition: photo crosses y = 0
            top_starts_before = model.NewBoolVar(f"edge_top_start_{i}")
            top_ends_after = model.NewBoolVar(f"edge_top_end_{i}")
            touches_top = model.NewBoolVar(f"edge_top_{i}")
            model.Add(inner_y0 <= 0).OnlyEnforceIf(top_starts_before)
            model.Add(inner_y0 >= 1).OnlyEnforceIf(top_starts_before.Not())
            model.Add(inner_y1 >= 1).OnlyEnforceIf(top_ends_after)
            model.Add(inner_y1 <= 0).OnlyEnforceIf(top_ends_after.Not())
            model.AddBoolAnd([top_starts_before, top_ends_after]).OnlyEnforceIf(
                touches_top
            )
            model.AddBoolOr(
                [top_starts_before.Not(), top_ends_after.Not()]
            ).OnlyEnforceIf(touches_top.Not())

            top_len = _overlap_length(inner_x0, inner_x1, page_w, f"top_{i}")
            edge_top = model.NewIntVar(0, page_w, f"edge_top_len_{i}")
            model.Add(edge_top == top_len).OnlyEnforceIf(touches_top)
            model.Add(edge_top == 0).OnlyEnforceIf(touches_top.Not())
            edge_lengths.append(edge_top)

            # Bottom edge touch condition: photo crosses y = page_h
            bottom_starts_before = model.NewBoolVar(f"edge_bottom_start_{i}")
            bottom_ends_after = model.NewBoolVar(f"edge_bottom_end_{i}")
            touches_bottom = model.NewBoolVar(f"edge_bottom_{i}")
            model.Add(inner_y0 <= page_h - 1).OnlyEnforceIf(bottom_starts_before)
            model.Add(inner_y0 >= page_h).OnlyEnforceIf(bottom_starts_before.Not())
            model.Add(inner_y1 >= page_h).OnlyEnforceIf(bottom_ends_after)
            model.Add(inner_y1 <= page_h - 1).OnlyEnforceIf(bottom_ends_after.Not())
            model.AddBoolAnd(
                [bottom_starts_before, bottom_ends_after]
            ).OnlyEnforceIf(touches_bottom)
            model.AddBoolOr(
                [bottom_starts_before.Not(), bottom_ends_after.Not()]
            ).OnlyEnforceIf(touches_bottom.Not())

            bottom_len = _overlap_length(inner_x0, inner_x1, page_w, f"bottom_{i}")
            edge_bottom = model.NewIntVar(0, page_w, f"edge_bottom_len_{i}")
            model.Add(edge_bottom == bottom_len).OnlyEnforceIf(touches_bottom)
            model.Add(edge_bottom == 0).OnlyEnforceIf(touches_bottom.Not())
            edge_lengths.append(edge_bottom)

        edge_score = model.NewIntVar(
            0,
            2 * (self.page_w + self.page_h) * max(1, len(self.photos)),
            "edge_perimeter_score",
        )
        model.Add(edge_score == sum(edge_lengths))
        return edge_score

    def solve(self) -> list[PageLayout]:
        from ortools.sat.python import cp_model

        model = self.model
        cfg = self.cfg
        single_page = True

        # Variables: which page is photo i on?
        photo_page = [model.NewIntVar(0, 0, f"p_{i}") for i in range(len(self.photos))]
        for i, p in enumerate(self.photos):
            if p.id in self.pinned_photo_ids:
                model.Add(photo_page[i] == 0)

        # Coordinates on the page (including off-page margin)
        x = [
            model.NewIntVar(-self.m, self.page_w + self.m, f"x_{i}")
            for i in range(len(self.photos))
        ]
        y = [
            model.NewIntVar(-self.m, self.page_h + self.m, f"y_{i}")
            for i in range(len(self.photos))
        ]

        # Overlap and Face Constraints
        ij_areas = {}  # (i, j) -> IntVar for area of i.outer intersecting j.inner
        areas_outside = []  # Index i -> area of photo i outside live rect
        v_areas = []  # Index i -> visible inner area used for diagnostics (inner ∩ live_rect)
        photo_contact_lengths: list[Any] = []
        photo_contact_bounds: list[int] = []

        def _axis_overlap_len(
            start_a: Any,
            end_a: Any,
            start_b: Any,
            end_b: Any,
            span_limit: int,
            name: str,
        ) -> Any:
            coord_min = -self.m - span_limit
            coord_max = max(self.page_w, self.page_h) + self.m + span_limit
            overlap_start = model.NewIntVar(coord_min, coord_max, f"ov_{name}_start")
            overlap_end = model.NewIntVar(coord_min, coord_max, f"ov_{name}_end")
            model.AddMaxEquality(overlap_start, [start_a, start_b])
            model.AddMinEquality(overlap_end, [end_a, end_b])

            raw_min = coord_min - coord_max
            raw_max = coord_max - coord_min
            raw = model.NewIntVar(raw_min, raw_max, f"ov_{name}_raw")
            model.Add(raw == overlap_end - overlap_start)

            overlap = model.NewIntVar(0, span_limit, f"ov_{name}_len")
            model.AddMaxEquality(overlap, [0, raw])
            return overlap

        for i, p1 in enumerate(self.photos):
            # 2. Visibility / Occlusion setup
            inner_w = p1.inner_w_grid
            inner_h = p1.inner_h_grid
            inner_area = inner_w * inner_h
            vis = _add_live_intersection_and_area_outside(
                model,
                x_var=x[i],
                y_var=y[i],
                inner_w=inner_w,
                inner_h=inner_h,
                page_w=self.page_w,
                page_h=self.page_h,
                page_margin=self.lm,
                name_suffix=str(i),
            )
            ix_start = vis.ix_start
            iy_start = vis.iy_start
            ix_end = vis.ix_end
            iy_end = vis.iy_end

            # Coverage objective bookkeeping for single-page visibility
            # (inner rect, diagnostics only in this class).
            l_min_x, l_max_x = self.lm, self.page_w - self.lm
            l_min_y, l_max_y = self.lm, self.page_h - self.lm
            o_v_x_start = model.NewIntVar(l_min_x, l_max_x, f"ovx_s_{i}")
            o_v_x_end = model.NewIntVar(l_min_x, l_max_x, f"ovx_e_{i}")
            o_v_y_start = model.NewIntVar(l_min_y, l_max_y, f"ovy_s_{i}")
            o_v_y_end = model.NewIntVar(l_min_y, l_max_y, f"ovy_e_{i}")

            model.AddMaxEquality(o_v_x_start, [l_min_x, ix_start])
            model.AddMinEquality(o_v_x_end, [l_max_x, ix_start + inner_w])
            model.AddMaxEquality(o_v_y_start, [l_min_y, iy_start])
            model.AddMinEquality(o_v_y_end, [l_max_y, iy_start + inner_h])

            o_v_w = model.NewIntVar(0, inner_w, f"ovw_{i}")
            o_v_h = model.NewIntVar(0, inner_h, f"ovh_{i}")
            model.Add(o_v_w == o_v_x_end - o_v_x_start)
            model.Add(o_v_h == o_v_y_end - o_v_y_start)

            o_v_area = model.NewIntVar(0, inner_area, f"iva_{i}")
            model.AddMultiplicationEquality(o_v_area, [o_v_w, o_v_h])
            v_areas.append(o_v_area)

            areas_outside.append(vis.area_outside)

            # 3. Face safe zones must be within physical page bounds [0, page_w/h]
            _add_face_safe_bounds(
                model,
                ix_start=ix_start,
                iy_start=iy_start,
                face_rects_grid=p1.face_rects_grid,
                face_safe_grid=cfg.face_safe_grid,
                page_w=self.page_w,
                page_h=self.page_h,
            )

            for j, p2 in enumerate(self.photos):
                if i == j:
                    continue

                same_page = model.NewBoolVar(f"same_{i}_{j}")
                model.Add(photo_page[i] == photo_page[j]).OnlyEnforceIf(same_page)
                model.Add(photo_page[i] != photo_page[j]).OnlyEnforceIf(same_page.Not())

                # 3. Face-safe zones & Z-order occlusion
                # If i > j, i is on top of j.
                if i > j:
                    # 3b. Measure adjacency between i and j inner edges.
                    jx_start = x[j]
                    jy_start = y[j]
                    jx_end = jx_start + p2.inner_w_grid
                    jy_end = jy_start + p2.inner_h_grid
                    y_overlap_span = max(p1.inner_h_grid, p2.inner_h_grid)
                    x_overlap_span = max(p1.inner_w_grid, p2.inner_w_grid)

                    i_l_j_r = model.NewBoolVar(f"i_l_j_r_{i}_{j}")
                    model.Add(ix_start == jx_end).OnlyEnforceIf(i_l_j_r)
                    model.Add(ix_start != jx_end).OnlyEnforceIf(i_l_j_r.Not())
                    model.AddImplication(i_l_j_r, same_page)
                    i_l_j_r_active = model.NewBoolVar(f"i_l_j_r_active_{i}_{j}")
                    model.AddBoolAnd([i_l_j_r, same_page]).OnlyEnforceIf(i_l_j_r_active)
                    model.AddBoolOr([i_l_j_r.Not(), same_page.Not()]).OnlyEnforceIf(
                        i_l_j_r_active.Not()
                    )
                    overlap_l = _axis_overlap_len(
                        iy_start,
                        iy_end,
                        jy_start,
                        jy_end,
                        y_overlap_span,
                        f"i_l_j_r_{i}_{j}",
                    )
                    i_l_j_r_len = model.NewIntVar(
                        0, y_overlap_span, f"i_l_j_r_len_{i}_{j}"
                    )
                    model.Add(i_l_j_r_len == overlap_l).OnlyEnforceIf(i_l_j_r_active)
                    model.Add(i_l_j_r_len == 0).OnlyEnforceIf(i_l_j_r_active.Not())

                    i_r_j_l = model.NewBoolVar(f"i_r_j_l_{i}_{j}")
                    model.Add(ix_end == jx_start).OnlyEnforceIf(i_r_j_l)
                    model.Add(ix_end != jx_start).OnlyEnforceIf(i_r_j_l.Not())
                    model.AddImplication(i_r_j_l, same_page)
                    i_r_j_l_active = model.NewBoolVar(f"i_r_j_l_active_{i}_{j}")
                    model.AddBoolAnd([i_r_j_l, same_page]).OnlyEnforceIf(i_r_j_l_active)
                    model.AddBoolOr([i_r_j_l.Not(), same_page.Not()]).OnlyEnforceIf(
                        i_r_j_l_active.Not()
                    )
                    overlap_r = _axis_overlap_len(
                        iy_start,
                        iy_end,
                        jy_start,
                        jy_end,
                        y_overlap_span,
                        f"i_r_j_l_{i}_{j}",
                    )
                    i_r_j_l_len = model.NewIntVar(
                        0, y_overlap_span, f"i_r_j_l_len_{i}_{j}"
                    )
                    model.Add(i_r_j_l_len == overlap_r).OnlyEnforceIf(i_r_j_l_active)
                    model.Add(i_r_j_l_len == 0).OnlyEnforceIf(i_r_j_l_active.Not())

                    i_t_j_b = model.NewBoolVar(f"i_t_j_b_{i}_{j}")
                    model.Add(iy_start == jy_end).OnlyEnforceIf(i_t_j_b)
                    model.Add(iy_start != jy_end).OnlyEnforceIf(i_t_j_b.Not())
                    model.AddImplication(i_t_j_b, same_page)
                    i_t_j_b_active = model.NewBoolVar(f"i_t_j_b_active_{i}_{j}")
                    model.AddBoolAnd([i_t_j_b, same_page]).OnlyEnforceIf(i_t_j_b_active)
                    model.AddBoolOr([i_t_j_b.Not(), same_page.Not()]).OnlyEnforceIf(
                        i_t_j_b_active.Not()
                    )
                    overlap_t = _axis_overlap_len(
                        ix_start,
                        ix_end,
                        jx_start,
                        jx_end,
                        x_overlap_span,
                        f"i_t_j_b_{i}_{j}",
                    )
                    i_t_j_b_len = model.NewIntVar(
                        0, x_overlap_span, f"i_t_j_b_len_{i}_{j}"
                    )
                    model.Add(i_t_j_b_len == overlap_t).OnlyEnforceIf(i_t_j_b_active)
                    model.Add(i_t_j_b_len == 0).OnlyEnforceIf(i_t_j_b_active.Not())

                    i_b_j_t = model.NewBoolVar(f"i_b_j_t_{i}_{j}")
                    model.Add(iy_end == jy_start).OnlyEnforceIf(i_b_j_t)
                    model.Add(iy_end != jy_start).OnlyEnforceIf(i_b_j_t.Not())
                    model.AddImplication(i_b_j_t, same_page)
                    i_b_j_t_active = model.NewBoolVar(f"i_b_j_t_active_{i}_{j}")
                    model.AddBoolAnd([i_b_j_t, same_page]).OnlyEnforceIf(i_b_j_t_active)
                    model.AddBoolOr([i_b_j_t.Not(), same_page.Not()]).OnlyEnforceIf(
                        i_b_j_t_active.Not()
                    )
                    overlap_b = _axis_overlap_len(
                        ix_start,
                        ix_end,
                        jx_start,
                        jx_end,
                        x_overlap_span,
                        f"i_b_j_t_{i}_{j}",
                    )
                    i_b_j_t_len = model.NewIntVar(
                        0, x_overlap_span, f"i_b_j_t_len_{i}_{j}"
                    )
                    model.Add(i_b_j_t_len == overlap_b).OnlyEnforceIf(i_b_j_t_active)
                    model.Add(i_b_j_t_len == 0).OnlyEnforceIf(i_b_j_t_active.Not())

                    photo_contact_lengths.extend(
                        [i_l_j_r_len, i_r_j_l_len, i_t_j_b_len, i_b_j_t_len]
                    )
                    photo_contact_bounds.extend(
                        [y_overlap_span, y_overlap_span, x_overlap_span, x_overlap_span]
                    )

                    # i (higher-z) cannot overlap faces of j (lower-z)
                    for fr in p2.face_rects_grid:
                        safe_r = fr.expanded(cfg.face_safe_grid)
                        # i.inner must not overlap j.inner + safe_r
                        b_left = model.NewBoolVar(f"fbl_{i}_{j}")
                        model.Add(
                            x[i] + p1.inner_w_grid <= x[j] + safe_r.x
                        ).OnlyEnforceIf([same_page, b_left])
                        b_right = model.NewBoolVar(f"fbr_{i}_{j}")
                        model.Add(
                            x[i] >= x[j] + safe_r.x2
                        ).OnlyEnforceIf([same_page, b_right])
                        b_top = model.NewBoolVar(f"fbt_{i}_{j}")
                        model.Add(
                            y[i] + p1.inner_h_grid <= y[j] + safe_r.y
                        ).OnlyEnforceIf([same_page, b_top])
                        b_bottom = model.NewBoolVar(f"fbb_{i}_{j}")
                        model.Add(
                            y[i] >= y[j] + safe_r.y2
                        ).OnlyEnforceIf([same_page, b_bottom])
                        model.AddBoolOr(
                            [b_left, b_right, b_top, b_bottom]
                        ).OnlyEnforceIf(same_page)

                    # 4. Z-order overlap limits: area(i.inner intersect j.inner) <= limit
                    ix2_start = x[j]
                    iy2_start = y[j]
                    ij_area = _add_pairwise_ij_area(
                        model,
                        ix_start=x[i],
                        iy_start=y[i],
                        i_inner_w=p1.inner_w_grid,
                        i_inner_h=p1.inner_h_grid,
                        jx_start=ix2_start,
                        jy_start=iy2_start,
                        j_inner_w=p2.inner_w_grid,
                        j_inner_h=p2.inner_h_grid,
                        m=self.m,
                        page_w=self.page_w,
                        page_h=self.page_h,
                        name_suffix=f"{i}_{j}",
                        active_lit=same_page,
                    )
                    ij_areas[(i, j)] = ij_area

        # 4. Independent visibility and occlusion limits for each photo.
        _add_overlap_limit_constraints(
            model,
            photos=self.photos,
            cfg=cfg,
            areas_outside=areas_outside,
            ij_areas=ij_areas,
        )

        max_possible_area = sum(p.inner_w_grid * p.inner_h_grid for p in self.photos)
        max_occlusion_area = max_possible_area * max(1, len(self.photos) - 1)
        total_ij_occlusion = model.NewIntVar(0, max_occlusion_area, "total_ij_occlusion")
        if ij_areas:
            model.Add(total_ij_occlusion == sum(ij_areas.values()))
        else:
            model.Add(total_ij_occlusion == 0)

        if single_page:
            # Exact union of inner rectangles in live area for single-page optimization.
            live_x1, live_y1 = self.lm, self.lm
            live_x2, live_y2 = self.page_w - self.lm, self.page_h - self.lm
            live_w = live_x2 - live_x1
            live_h = live_y2 - live_y1
            live_area = live_w * live_h

            cell_covered_vars: list[Any] = []
            if self.photos:
                for cell_y in range(live_y1, live_y2):
                    for cell_x in range(live_x1, live_x2):
                        per_photo_cover: list[Any] = []
                        for i, p in enumerate(self.photos):
                            in_x_start = model.NewBoolVar(
                                f"cell_{cell_x}_{cell_y}_p{i}_x_start"
                            )
                            in_x_end = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_x_end")
                            in_y_start = model.NewBoolVar(
                                f"cell_{cell_x}_{cell_y}_p{i}_y_start"
                            )
                            in_y_end = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_y_end")

                            inner_x0 = x[i]
                            inner_y0 = y[i]
                            model.Add(inner_x0 <= cell_x).OnlyEnforceIf(in_x_start)
                            model.Add(inner_x0 > cell_x).OnlyEnforceIf(in_x_start.Not())
                            model.Add(
                                inner_x0 + p.inner_w_grid > cell_x
                            ).OnlyEnforceIf(in_x_end)
                            model.Add(inner_x0 + p.inner_w_grid <= cell_x).OnlyEnforceIf(
                                in_x_end.Not()
                            )

                            model.Add(inner_y0 <= cell_y).OnlyEnforceIf(in_y_start)
                            model.Add(inner_y0 > cell_y).OnlyEnforceIf(in_y_start.Not())
                            model.Add(
                                inner_y0 + p.inner_h_grid > cell_y
                            ).OnlyEnforceIf(in_y_end)
                            model.Add(inner_y0 + p.inner_h_grid <= cell_y).OnlyEnforceIf(
                                in_y_end.Not()
                            )

                            covers_cell = model.NewBoolVar(
                                f"cell_{cell_x}_{cell_y}_p{i}_cover"
                            )
                            model.AddBoolAnd([in_x_start, in_x_end, in_y_start, in_y_end]).OnlyEnforceIf(
                                covers_cell
                            )
                            model.AddBoolOr(
                                [
                                    in_x_start.Not(),
                                    in_x_end.Not(),
                                    in_y_start.Not(),
                                    in_y_end.Not(),
                                ]
                            ).OnlyEnforceIf(covers_cell.Not())
                            per_photo_cover.append(covers_cell)

                        covered = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_covered")
                        model.AddBoolOr(per_photo_cover).OnlyEnforceIf(covered)
                        model.AddBoolAnd([p.Not() for p in per_photo_cover]).OnlyEnforceIf(
                            covered.Not()
                        )
                        cell_covered_vars.append(covered)

            coverage_score = model.NewIntVar(0, live_area, "cov_score")
            if cell_covered_vars:
                model.Add(coverage_score == sum(cell_covered_vars))
            else:
                model.Add(coverage_score == 0)
            edge_score = self._build_page_edge_perimeter_score(model, x, y)
            pair_contact_bound = sum(photo_contact_bounds)
            contact_bound = 2 * (self.page_w + self.page_h) * len(self.photos) + pair_contact_bound
            contact_score = model.NewIntVar(0, contact_bound, "contact_score")
            model.Add(contact_score == edge_score + sum(photo_contact_lengths))
            model.Maximize(coverage_score * 1000 + contact_score)
            time_limit = self.cfg.page_time
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        status = solver.Solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(
                f"CP-SAT failed to find a valid layout (status {status})"
            )

        results = []
        page_state = PageState(cfg=cfg)
        # Reconstruct PageState incrementally in input order (z-order).
        for i in range(len(self.photos)):
            photo = self.photos[i]
            px = solver.Value(x[i])
            py = solver.Value(y[i])

            # Use _placement_valid which checks all constraints against already placed photos
            res = _placement_valid(photo, page_state, px, py, return_reason=True)
            if isinstance(res, tuple):
                _, reason = res
                # Detailed debug output for reconstruction failure
                msg = [
                    "\nCP-SAT RECONSTRUCTION FAILURE:",
                    f"  Photo: {photo.path} (ID: {photo.id})",
                    f"  Target Position (outer.x, outer.y): ({px}, {py})",
                    f"  Violation: {reason}",
                    "  Photo Details:",
                    f"    Outer Dims: {photo.outer_w_grid}x{photo.outer_h_grid}",
                    f"    Inner Dims: {photo.inner_w_grid}x{photo.inner_h_grid}",
                    f"    Face Count: {photo.face_count}",
                    f"    Face Rects (grid relative to inner): {[str(f) for f in photo.face_rects_grid]}",
                ]
                if page_state.placements:
                    msg.append("  Existing Placements on Page:")
                    for existing_pl in page_state.placements:
                        msg.append(
                            f"    - {existing_pl.path}: Outer={existing_pl.outer}, "
                            f"Inner={existing_pl.inner}, Occluded={existing_pl.occluded_area_est}"
                        )
                else:
                    msg.append("  Existing Placements: None")

                raise RuntimeError("\n".join(msg))

            add_placement_to_page(page_state, res)

        results.append(PageLayout(placements=page_state.placements))

        return results


def calculate_page_coverage(
    page: PageLayout, cfg: Config
) -> float:
    """Calculate visible area / live area ratio for a page."""
    live_rect = GridRect(
        cfg.page_margin_grid,
        cfg.page_margin_grid,
        cfg.page_w_grid - 2 * cfg.page_margin_grid,
        cfg.page_h_grid - 2 * cfg.page_margin_grid,
    )
    live_area = live_rect.w * live_rect.h
    if live_area <= 0:
        return 0.0

    return len(_covered_grid_cells_for_page(page, cfg)) / live_area


def create_hero_page(photo: Photo, cfg: Config) -> PageLayout:
    """Create a dedicated page for a hero photo, centered and maximally sized.

    Hero sizing now uses the same grid-constrained crop logic as normal placements.
    """
    live_w_px = int(round(cfg.page_w_in * cfg.dpi))
    live_h_px = int(round(cfg.page_h_in * cfg.dpi))
    scale = min(live_w_px / float(photo.w_px), live_h_px / float(photo.h_px), 1.0)
    nominal_w_px = max(1, int(round(photo.w_px * scale)))
    nominal_h_px = max(1, int(round(photo.h_px * scale)))

    hero = replace(photo)
    hero._apply_grid_constrained_size(cfg, nominal_w_px, nominal_h_px)

    inner_w_grid = hero.inner_w_grid
    inner_h_grid = hero.inner_h_grid
    outer_w_grid = hero.outer_w_grid
    outer_h_grid = hero.outer_h_grid

    # Center on page
    outer_x = (cfg.page_w_grid - outer_w_grid) // 2
    outer_y = (cfg.page_h_grid - outer_h_grid) // 2
    inner_x = outer_x
    inner_y = outer_y

    outer = GridRect(outer_x, outer_y, outer_w_grid, outer_h_grid)
    inner = GridRect(inner_x, inner_y, inner_w_grid, inner_h_grid)

    # Compute face rects in page coordinates (accounting for crop and scale)
    face_rects_page = [
        GridRect(inner_x + fr.x, inner_y + fr.y, fr.w, fr.h) for fr in hero.face_rects_grid
    ]
    face_safe_rects_page = [fr.expanded(cfg.face_safe_grid) for fr in face_rects_page]

    placement = Placement(
        photo_id=photo.id,
        path=photo.path,
        face_count=photo.face_count,
        outer=outer,
        inner=inner,
        face_rects_page=face_rects_page,
        face_safe_rects_page=face_safe_rects_page,
        inner_area=inner.area,
        occluded_area_est=0,
        inner_w_px=hero.inner_w_px,
        inner_h_px=hero.inner_h_px,
        crop_x=hero.crop_x,
        crop_y=hero.crop_y,
        crop_w=hero.crop_w,
        crop_h=hero.crop_h,
    )

    return PageLayout(placements=[placement])


def find_optimal_insertion(
    hero: Photo,
    pages: list[PageLayout],
    photo_map: dict[int, Photo],
) -> int:
    """Find page index minimizing local sort-order distance around the hero.

    Cost for inserting at position pos:
    - abs(hero_rank - prev_page_latest_rank)
    - abs(next_page_earliest_rank - hero_rank)

    We use virtual sentinels at the book boundaries so edge positions are
    comparable with interior positions.
    """
    if not pages:
        return 0

    sorted_photos = _sort_photos(list(photo_map.values()))
    rank_by_photo_id = {p.id: idx for idx, p in enumerate(sorted_photos)}
    hero_rank = rank_by_photo_id.get(hero.id)
    if hero_rank is None:
        raise RuntimeError(f"Hero photo missing from photo map: photo_id={hero.id}")

    n = len(pages)
    boundary_min_rank = -1
    boundary_max_rank = len(sorted_photos)
    page_min_rank: list[int | None] = []
    page_max_rank: list[int | None] = []
    for pg in pages:
        ranks = [rank_by_photo_id[pl.photo_id] for pl in pg.placements if pl.photo_id in rank_by_photo_id]
        if not ranks:
            page_min_rank.append(None)
            page_max_rank.append(None)
            continue
        page_min_rank.append(min(ranks))
        page_max_rank.append(max(ranks))

    best_pos = 0
    best_cost = float("inf")

    for pos in range(n + 1):
        prev_rank = boundary_min_rank
        if pos > 0 and page_max_rank[pos - 1] is not None:
            prev_rank = int(page_max_rank[pos - 1])

        next_rank = boundary_max_rank
        if pos < n and page_min_rank[pos] is not None:
            next_rank = int(page_min_rank[pos])

        cost = abs(hero_rank - prev_rank) + abs(next_rank - hero_rank)

        if cost < best_cost:
            best_cost = cost
            best_pos = pos

    return best_pos


def improve_underfilled_pages(
    pages: list[PageLayout], photos: list[Photo], cfg: Config
) -> list[PageLayout]:
    """Greedily try to pull photos from later pages into underfilled earlier pages."""
    if len(pages) < 2:
        return pages

    photo_map = {p.id: p for p in photos}
    current_pages = [list(p.placements) for p in pages]

    # Iterate through pages looking for underfilled ones
    for i in range(len(current_pages) - 1):
        cov = calculate_page_coverage(PageLayout(current_pages[i]), cfg)
        if cov >= 0.95:
            continue

        # Try to steal 1 or 2 photos from subsequent pages
        # Collect candidates from the immediately following pages
        candidates: list[tuple[int, int]] = []  # (page_idx, placement_idx)
        for j in range(i + 1, len(current_pages)):
            for k, pl in enumerate(current_pages[j]):
                candidates.append((j, k))
                if len(candidates) >= 5:  # Don't look too far ahead
                    break
            if len(candidates) >= 5:
                break

        for cand_page_idx, cand_pl_idx in candidates:
            cand_pl = current_pages[cand_page_idx][cand_pl_idx]
            cand_photo = photo_map[cand_pl.photo_id]

            # Try to solve page i with its current photos + this candidate
            test_photos_ids = [pl.photo_id for pl in current_pages[i]] + [cand_photo.id]
            # Keep original z-order (list order)
            test_photos = [photo_map[pid] for pid in sorted(test_photos_ids)]

            try:
                # Use a tighter time limit for these small local solves
                import dataclasses

                local_cfg = Config(**dataclasses.asdict(cfg))
                local_cfg.page_time = 1.0
                placer = CPSatPlacer(test_photos, local_cfg, max_pages=1)
                new_layouts = placer.solve()

                if new_layouts:
                    new_page = new_layouts[0]
                    new_cov = calculate_page_coverage(new_page, cfg)
                    if new_cov > cov:
                        # Improvement found!
                        current_pages[i] = new_page.placements
                        current_pages[cand_page_idx].pop(cand_pl_idx)
                        cov = new_cov
                        # If a page becomes empty, we'll filter it out later
            except RuntimeError:
                # Local solve failed to fit, just continue
                pass

    # Filter out any pages that were emptied and wrap back in PageLayout
    return [PageLayout(pl) for pl in current_pages if pl]


def _max_scale_to_keep_300_dpi(photo: Photo, cfg: Config) -> float:
    if cfg.dpi <= 0 or photo.inner_w_px <= 0 or photo.inner_h_px <= 0:
        return 1.0
    if photo.w_px <= 0 or photo.h_px <= 0:
        return 1.0

    width_scale = photo.w_px * cfg.dpi / (photo.inner_w_px * 300.0)
    height_scale = photo.h_px * cfg.dpi / (photo.inner_h_px * 300.0)
    return min(width_scale, height_scale)


def _scaled_page_photo(photo: Photo, cfg: Config, scale_factor: float) -> Photo:
    if scale_factor <= 1.0:
        return photo

    scaled = replace(photo)
    nominal_w_px = max(1, int(round(photo.inner_w_px * scale_factor)))
    nominal_h_px = max(1, int(round(photo.inner_h_px * scale_factor)))

    inner_w_in = nominal_w_px / cfg.dpi
    inner_h_in = nominal_h_px / cfg.dpi

    # Keep within page-safe bounds (same as populate_sizes).
    max_inner_w = cfg.page_w_in + 2 * cfg.bleed_in
    max_inner_h = cfg.page_h_in + 2 * cfg.bleed_in
    grid_safe_w = cfg.page_w_in - 0.001
    grid_safe_h = cfg.page_h_in - 0.001
    scale_back = min(
        1.0,
        max_inner_w / inner_w_in if inner_w_in > 0 else 1.0,
        max_inner_h / inner_h_in if inner_h_in > 0 else 1.0,
        grid_safe_w / inner_w_in if inner_w_in > 0 else 1.0,
        grid_safe_h / inner_h_in if inner_h_in > 0 else 1.0,
    )
    if scale_back < 1.0:
        inner_w_in *= scale_back
        inner_h_in *= scale_back
        nominal_w_px = int(round(inner_w_in * cfg.dpi))
        nominal_h_px = int(round(inner_h_in * cfg.dpi))

    face_rects_in_temp = scaled._faces_for_inner_px(nominal_w_px, nominal_h_px, cfg.dpi)

    # Keep faces within safety envelope after scaling.
    if face_rects_in_temp:
        min_x = min(fr.x for fr in face_rects_in_temp)
        min_y = min(fr.y for fr in face_rects_in_temp)
        max_x2 = max(fr.x2 for fr in face_rects_in_temp)
        max_y2 = max(fr.y2 for fr in face_rects_in_temp)
        span_w = max_x2 - min_x
        span_h = max_y2 - min_y

        avail_w = cfg.page_w_in - 2 * cfg.face_safe_in
        avail_h = cfg.page_h_in - 2 * cfg.face_safe_in
        scale_face = min(
            1.0,
            avail_w / span_w if span_w > 0 else 1.0,
            avail_h / span_h if span_h > 0 else 1.0,
        )
        if scale_face < 1.0:
            nominal_w_px = int(round(nominal_w_px * scale_face))
            nominal_h_px = int(round(nominal_h_px * scale_face))

    max_nominal_w_px = nominal_w_px
    max_nominal_h_px = nominal_h_px

    target_scale = min(
        nominal_w_px / float(photo.inner_w_px),
        nominal_h_px / float(photo.inner_h_px),
    )
    if target_scale > 1.0:
        snapped_scale = _quantize_scale_to_grid_units(photo, cfg, target_scale)
        if snapped_scale < target_scale:
            nominal_w_px = max(1, int(round(photo.inner_w_px * snapped_scale)))
            nominal_h_px = max(1, int(round(photo.inner_h_px * snapped_scale)))

    scaled._apply_grid_constrained_size(cfg, nominal_w_px, nominal_h_px)
    if (
        scaled.inner_w_grid <= photo.inner_w_grid
        and scaled.inner_h_grid <= photo.inner_h_grid
    ):
        grid_px = grid_to_pixels(1, cfg.dpi)
        assert grid_px > 0
        max_grid_w = max(photo.inner_w_grid, max_nominal_w_px // grid_px)
        max_grid_h = max(photo.inner_h_grid, max_nominal_h_px // grid_px)
        growth_candidates: list[tuple[int, int]] = []
        if max_grid_w > photo.inner_w_grid:
            growth_candidates.append((photo.inner_w_grid + 1, photo.inner_h_grid))
        if max_grid_h > photo.inner_h_grid:
            growth_candidates.append((photo.inner_w_grid, photo.inner_h_grid + 1))
        growth_candidates.sort(key=lambda dims: (dims[0] * dims[1], dims[0] + dims[1]))

        for cand_w_grid, cand_h_grid in growth_candidates:
            trial = replace(photo)
            trial._apply_grid_constrained_size(
                cfg,
                grid_to_pixels(cand_w_grid, cfg.dpi),
                grid_to_pixels(cand_h_grid, cfg.dpi),
            )
            if (
                trial.inner_w_grid > photo.inner_w_grid
                or trial.inner_h_grid > photo.inner_h_grid
            ):
                scaled = trial
                break

    return scaled


def _reflow_scale_factor(
    covered_ratio: float, overlap_waste: float
) -> float:
    """Scale factor needed to recover the missing coverage area.

    Uses:
        scale = sqrt(1 + missing / (covered * (1 - overlap_waste))).

    If coverage is not in a valid open interval or overlap_waste blocks all
    recoverable area, returns 1.0 (no scaling).
    """
    if covered_ratio <= 0.0 or covered_ratio >= 1.0:
        return 1.0
    usable_area = 1.0 - overlap_waste
    if usable_area <= 0.0:
        return 1.0

    return math.sqrt(1.0 + (1.0 - covered_ratio) / (covered_ratio * usable_area))


def _quantize_scale_to_grid_units(
    photo: Photo, cfg: Config, target_scale: float
) -> float:
    """Snap a uniform scale factor down to a nearby grid-aligned value.

    Search a small window of candidate grid sizes around the target and pick the
    largest uniform scale that does not exceed the target. This preserves the
    intent of a coverage-based scale while reducing discretization waste from
    pixel-to-grid conversions.
    """
    if target_scale <= 1.0:
        return target_scale
    if photo.inner_w_px <= 0 or photo.inner_h_px <= 0:
        return target_scale
    grid_px = grid_to_pixels(1, cfg.dpi)
    if grid_px <= 0:
        return target_scale

    target_grid_w = photo.inner_w_px * target_scale / grid_px
    target_grid_h = photo.inner_h_px * target_scale / grid_px
    base_grid_w = max(1, int(round(target_grid_w)))
    base_grid_h = max(1, int(round(target_grid_h)))

    snapped = target_scale
    did_snap = False
    for gw in range(base_grid_w - 2, base_grid_w + 3):
        if gw <= 0:
            continue
        s_w = gw * grid_px / float(photo.inner_w_px)
        for gh in range(base_grid_h - 2, base_grid_h + 3):
            if gh <= 0:
                continue
            s_h = gh * grid_px / float(photo.inner_h_px)
            candidate = min(s_w, s_h)
            if candidate <= 1.0 or candidate > target_scale:
                continue
            if (not did_snap) or candidate > snapped:
                snapped = candidate
                did_snap = True

    if not did_snap:
        return target_scale
    return snapped


def _embiggen_photos_to_reverse(
    photos: list[Photo],
    cfg: Config,
    covered_ratio: float,
    debug: bool = False,
    page_no: int = 0,
    reverse_scale: float | None = None,
    target_indices: Optional[set[int]] = None,
) -> tuple[list[Photo], bool]:
    if covered_ratio <= 0.0 or covered_ratio >= 1.0:
        return photos, False

    if reverse_scale is None:
        reverse_scale = _reflow_scale_factor(covered_ratio, cfg.overlap_max)
    if reverse_scale <= 1.0:
        if debug:
            print(
                f"Page {page_no}: Reflow request {reverse_scale:.3f} "
                "does not require growth"
            )
        return photos, False
    dpi_limited: list[str] = []
    max_scale_requested = reverse_scale
    scaled_count = 0
    capped_count = 0
    total_count = len(photos)
    selected_ids = None if target_indices is None else set(target_indices)
    selected_count = total_count if selected_ids is None else len(selected_ids)

    if debug:
        uncovered_ratio = clamp(1.0 - covered_ratio, 0.0, 1.0)
        live_area = (cfg.page_w_in - 2 * cfg.page_margin_in) * (
            cfg.page_h_in - 2 * cfg.page_margin_in
        )
        uncovered_area = uncovered_ratio * live_area
        print(
            f"Page {page_no}: "
            "reflow reverse target: "
            f"uncovered_ratio={uncovered_ratio:.3f} "
            f"({uncovered_area:.2f} sq in), "
            f"scale_factor={reverse_scale:.3f}"
        )

    embiggened: list[Photo] = []
    did_change = False
    for photo in photos:
        if selected_ids is not None and photo.id not in selected_ids:
            embiggened.append(photo)
            continue

        max_allowed = _max_scale_to_keep_300_dpi(photo, cfg)
        scale_factor = min(reverse_scale, max_allowed)
        scaled = _scaled_page_photo(photo, cfg, scale_factor)
        embiggened.append(scaled)
        reason = "coverage"
        if max_allowed < max_scale_requested:
            reason = "dpi-cap"
            capped_count += 1
            if debug and scale_factor > 1.0:
                dpi_limited.append(
                    f"{photo.id} ({Path(photo.path).name})"
                )

        changed = (
            scaled.inner_w_px != photo.inner_w_px
            or scaled.inner_h_px != photo.inner_h_px
        )

        if debug and (scale_factor != 1.0 or changed):
            print(
                f"Page {page_no}: "
                f"      photo {photo.id}: requested={max_scale_requested:.3f}, "
                f"cap={max_allowed:.3f}, applied={scale_factor:.3f}, {reason}"
            )
        if changed:
            scaled_count += 1
            did_change = True

    if debug:
        if not did_change:
            if selected_count >= total_count and capped_count >= total_count:
                print(
                    f"Page {page_no}: Reflow request {max_scale_requested:.3f} "
                    "did not grow any photo (all capped to <=1.000 by DPI/page constraints)"
                )
            else:
                print(
                    f"Page {page_no}: Reflow request {max_scale_requested:.3f} "
                    f"did not grow any photo (selected {scaled_count}/{selected_count})"
                )
        else:
            print(
                f"Page {page_no}: Reflow request {max_scale_requested:.3f} "
                f"grew {scaled_count}/{selected_count} photos"
            )
        if dpi_limited:
            print(f"Page {page_no}: DPI-limited photos: " + ", ".join(dpi_limited))
        else:
            print(f"Page {page_no}: No photos were capped by DPI limit")

    return embiggened, did_change


def _shrink_page_photo_on_long_side(photo: Photo, cfg: Config) -> Photo:
    target_w_grid = photo.inner_w_grid
    target_h_grid = photo.inner_h_grid
    if photo.inner_w_grid >= photo.inner_h_grid:
        target_w_grid -= 1
    else:
        target_h_grid -= 1

    if target_w_grid < 1 or target_h_grid < 1:
        return photo

    shrunk = replace(photo)
    shrunk._apply_grid_constrained_size(
        cfg,
        grid_to_pixels(target_w_grid, cfg.dpi),
        grid_to_pixels(target_h_grid, cfg.dpi),
    )
    return shrunk


def _shrink_page_photo_by_ratio(photo: Photo, cfg: Config, scale_factor: float) -> Photo:
    if scale_factor >= 1.0:
        return photo

    assert scale_factor > 0.0
    assert photo.inner_w_px > 0
    assert photo.inner_h_px > 0

    shrunk = replace(photo)
    nominal_w_px = int(round(photo.inner_w_px * scale_factor))
    nominal_h_px = int(round(photo.inner_h_px * scale_factor))
    assert nominal_w_px > 0
    assert nominal_h_px > 0
    shrunk._apply_grid_constrained_size(cfg, nominal_w_px, nominal_h_px)
    return shrunk


def _shrink_largest_photos_once(
    photos: list[Photo], cfg: Config, shrink_count: int
) -> tuple[list[Photo], list[int], list[str], bool]:
    if shrink_count <= 0:
        return photos, [], [], False

    eligible_indices = [
        i
        for i, photo in enumerate(photos)
        if max(photo.inner_w_grid, photo.inner_h_grid) > 1
    ]
    eligible_indices.sort(
        key=lambda i: (
            photos[i].inner_w_grid * photos[i].inner_h_grid,
            max(photos[i].inner_w_grid, photos[i].inner_h_grid),
            photos[i].id,
        ),
        reverse=True,
    )
    target_indices = eligible_indices[:shrink_count]
    if not target_indices:
        return photos, [], [], False

    target_index_set = set(target_indices)
    target_ids: list[int] = []
    changed_photo_sizes: list[str] = []
    shrunk_photos: list[Photo] = []
    did_change = False
    for i, photo in enumerate(photos):
        if i not in target_index_set:
            shrunk_photos.append(photo)
            continue

        target_ids.append(photo.id)
        shrunk = _shrink_page_photo_on_long_side(photo, cfg)
        shrunk_photos.append(shrunk)
        if (
            shrunk.inner_w_px != photo.inner_w_px
            or shrunk.inner_h_px != photo.inner_h_px
        ):
            changed_photo_sizes.append(
                f"{photo.id}=({photo.inner_w_px},{photo.inner_h_px})->({shrunk.inner_w_px},{shrunk.inner_h_px})"
            )
            did_change = True

    return shrunk_photos, target_ids, changed_photo_sizes, did_change


def _solve_single_page_with_budget(photos: list[Photo], cfg: Config) -> list[PageLayout]:
    global _LAST_SINGLE_PAGE_SOLVE_TIMING
    build_start = time.perf_counter()
    solve_start = build_start
    build_s = 0.0
    solve_s = 0.0
    try:
        placer = CPSatPlacer(photos, cfg, max_pages=1)
        solve_start = time.perf_counter()
        build_s = solve_start - build_start
        pages = placer.solve()
        solve_s = time.perf_counter() - solve_start
        return pages
    except RuntimeError:
        return []
    finally:
        finished = time.perf_counter()
        if build_s == 0.0:
            build_s = min(finished - build_start, max(0.0, solve_start - build_start))
        if solve_s == 0.0 and solve_start > build_start:
            solve_s = finished - solve_start
        _LAST_SINGLE_PAGE_SOLVE_TIMING = _SinglePageSolveTiming(
            build_s=build_s,
            solve_s=solve_s,
            total_s=finished - build_start,
        )


@dataclass
class _SinglePageSolveTiming:
    build_s: float
    solve_s: float
    total_s: float


_LAST_SINGLE_PAGE_SOLVE_TIMING: _SinglePageSolveTiming | None = None


def _consume_single_page_solve_timing() -> _SinglePageSolveTiming | None:
    global _LAST_SINGLE_PAGE_SOLVE_TIMING
    timing = _LAST_SINGLE_PAGE_SOLVE_TIMING
    _LAST_SINGLE_PAGE_SOLVE_TIMING = None
    return timing


@dataclass
class _ReflowPagePassResult:
    layout: PageLayout
    coverage: float
    photos: list[Photo]
    pass_no: int
    attempt: int
    phase_label: str | None
    entered_shrink_loop: bool
    final_solve_attempted: bool
    log_lines: list[str]
    layout_records: list[dict[str, Any]]


@dataclass
class _LastPageBinpackBootstrapResult:
    layout: PageLayout
    photos: list[Photo]
    dpi_limited: bool
    log_lines: list[str]
    layout_records: list[dict[str, Any]]


def _translate_page_layout(page: PageLayout, dx: int, dy: int) -> PageLayout:
    if dx == 0 and dy == 0:
        return page

    def shift_rect(rect: GridRect) -> GridRect:
        return GridRect(rect.x + dx, rect.y + dy, rect.w, rect.h)

    return PageLayout(
        placements=[
            replace(
                placement,
                outer=shift_rect(placement.outer),
                inner=shift_rect(placement.inner),
                face_rects_page=[shift_rect(face) for face in placement.face_rects_page],
                face_safe_rects_page=[
                    shift_rect(face) for face in placement.face_safe_rects_page
                ],
            )
            for placement in page.placements
        ]
    )


def _anchor_sparse_page_to_top_outer_edge(
    page: PageLayout, cfg: Config, page_num: int
) -> PageLayout:
    if not page.placements:
        return page

    live = PageState(cfg).live_rect()
    min_x = min(placement.inner.x for placement in page.placements)
    max_x2 = max(placement.inner.x2 for placement in page.placements)
    min_y = min(placement.inner.y for placement in page.placements)
    dx = live.x - min_x if page_num % 2 == 1 else live.x2 - max_x2
    dy = live.y - min_y
    return _translate_page_layout(page, dx, dy)


def _solve_last_page_binpack_layout(
    photos: list[Photo], cfg: Config, page_num: int
) -> PageLayout | None:
    from photobook.lower_bound import solve_last_page_no_overlap

    if not photos:
        return PageLayout(placements=[])

    result = solve_last_page_no_overlap(
        photos,
        cfg,
        align_right=page_num % 2 == 0,
    )
    if result.selected_ids != {photo.id for photo in photos}:
        return None
    return PageLayout(placements=result.placements)


def _bootstrap_last_page_binpack_growth(
    page_photos: list[Photo], cfg: Config, page_num: int
) -> _LastPageBinpackBootstrapResult | None:
    seeded_layout = _solve_last_page_binpack_layout(page_photos, cfg, page_num)
    if seeded_layout is None:
        return None

    log_lines = ["last_page_binpack seed=success"]
    layout_records = [
        _reflow_layout_record(
            seeded_layout,
            cfg,
            page_num=page_num,
            stage="last_page_binpack_seed",
            solver="lower_bound",
        )
    ]
    best_layout = seeded_layout
    best_photos = page_photos
    growth_step = 1.1
    iteration = 0

    while True:
        iteration += 1
        grown_photos: list[Photo] = []
        did_grow = False
        has_dpi_flexible_photo = False
        capped_ids: list[int] = []

        for photo in best_photos:
            max_allowed = _max_scale_to_keep_300_dpi(photo, cfg)
            if max_allowed > 1.0:
                has_dpi_flexible_photo = True
            applied_scale = min(growth_step, max_allowed)
            grown = _scaled_page_photo(photo, cfg, applied_scale)
            if (
                grown.inner_w_px != photo.inner_w_px
                or grown.inner_h_px != photo.inner_h_px
            ):
                did_grow = True
            elif max_allowed < growth_step:
                capped_ids.append(photo.id)
            grown_photos.append(grown)

        if not did_grow:
            stop_reason = "dpi_limit" if not has_dpi_flexible_photo else "no_effective_growth"
            log_lines.append(
                " ".join(
                    [
                        f"last_page_binpack iter={iteration}",
                        f"stop={stop_reason}",
                        f"capped={capped_ids}",
                    ]
                )
            )
            return _LastPageBinpackBootstrapResult(
                layout=best_layout,
                photos=best_photos,
                dpi_limited=not has_dpi_flexible_photo,
                log_lines=log_lines,
                layout_records=layout_records,
            )

        grown_layout = _solve_last_page_binpack_layout(grown_photos, cfg, page_num)
        if grown_layout is None:
            log_lines.append(
                f"last_page_binpack iter={iteration} stop=pack_failed"
            )
            return _LastPageBinpackBootstrapResult(
                layout=best_layout,
                photos=best_photos,
                dpi_limited=False,
                log_lines=log_lines,
                layout_records=layout_records,
            )

        best_layout = grown_layout
        best_photos = grown_photos
        log_lines.append(
            f"last_page_binpack iter={iteration} status=success coverage={calculate_page_coverage(best_layout, cfg):.3f}"
        )
        layout_records.append(
            _reflow_layout_record(
                best_layout,
                cfg,
                page_num=page_num,
                stage="last_page_binpack_grow",
                solver="lower_bound",
                iteration=iteration,
                scale_ratio=growth_step,
            )
        )

def _run_reflow_page_pass(
    page: PageLayout,
    page_photos: list[Photo],
    cfg: Config,
    *,
    page_num: int,
    rough_solve_time: float,
    final_solve_time: float,
    reflow_progress: Any = None,
    pass_no: int = 1,
    grow_only: bool = False,
) -> _ReflowPagePassResult:
    import copy

    page_log_lines = [
        f"pass={pass_no} rough_time={rough_solve_time:.3f} final_time={final_solve_time:.3f}"
    ]
    layout_records: list[dict[str, Any]] = []
    incoming_cover = calculate_page_coverage(page, cfg)
    page_log_lines.append(
        f"incoming coverage={incoming_cover:.3f} photos={len(page.placements)}"
    )

    rough_solve_cfg = copy.copy(cfg)
    rough_solve_cfg.page_time = rough_solve_time

    final_solve_cfg = copy.copy(cfg)
    final_solve_cfg.page_time = final_solve_time

    live_area = (cfg.page_w_in - 2 * cfg.page_margin_in) * (
        cfg.page_h_in - 2 * cfg.page_margin_in
    )
    first_layout = page
    first_cover = incoming_cover
    page_log_lines.append("rough_local_solve skipped; using incoming layout as baseline")

    if cfg.debug_ascii:
        print(
            f"Reflow page {page_num}: "
            f"iter0_incoming_coverage={incoming_cover:.3f}, "
            "iter1_local_solve=SKIPPED (using incoming layout as rough baseline)"
        )

    best_cover = first_cover
    best_layout = first_layout
    best_photos = page_photos
    best_attempt = 0
    best_phase_label: str | None = None
    entered_shrink_loop = False
    final_solve_attempted = False
    grow_found_improvement = False
    if first_cover < REFLOW_TARGET_COVERAGE:
        reverse_scale = _reflow_scale_factor(first_cover, cfg.overlap_max)
        fixed_cover_for_reflow = first_cover
        if cfg.debug_ascii:
            print(
                f"Page {page_num}: reflow_iter loop start: "
                f"fixed reverse_scale={reverse_scale:.3f}, "
                f"start_coverage={first_cover:.3f}"
            )

        iteration = 0
        grow_target_count = len(page_photos)
        grow_baseline_photos = page_photos
        last_successful_photos = page_photos

        def _eligible_scaleable_photos(
            photos_for_selection: list[Photo],
        ) -> list[int]:
            indices = [
                (i, pl)
                for i, pl in enumerate(photos_for_selection)
                if _max_scale_to_keep_300_dpi(pl, cfg) > 1.0
            ]
            indices.sort(key=lambda item: item[1].inner_w_px * item[1].inner_h_px)
            return [i for i, _ in indices]

        def _backoff_after_unsuccessful_grow(
            reason: str,
            extra: str = "",
        ) -> bool:
            nonlocal grow_target_count, grow_baseline_photos
            suffix = f" {extra}" if extra else ""
            page_log_lines.append(
                f"iter={iteration} stop={reason}{suffix} coverage={best_cover:.3f}"
            )
            grow_target_count //= 2
            grow_baseline_photos = (
                last_successful_photos if grow_found_improvement else page_photos
            )
            return grow_target_count > 0

        while True:
            iteration += 1
            if reflow_progress is not None:
                reflow_progress.set_postfix_str(f"grow {iteration}: {best_cover:.3f}")
            if best_cover >= REFLOW_TARGET_COVERAGE:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping ({REFLOW_TARGET_COVERAGE * 100:.1f}% target reached "
                        f"at {best_cover:.3f})"
                    )
                page_log_lines.append(
                    f"iter={iteration} stop=target_reached coverage={best_cover:.3f}"
                )
                break

            eligible = _eligible_scaleable_photos(grow_baseline_photos)
            if not eligible:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping (no DPI-flexible photos)"
                    )
                page_log_lines.append(
                    f"iter={iteration} stop=no_dpi_flexible_photos coverage={best_cover:.3f}"
                )
                break

            grow_target_count = min(grow_target_count, len(eligible))
            target_ids = {
                grow_baseline_photos[i].id for i in eligible[:grow_target_count]
            }
            if grow_target_count <= 0 or len(target_ids) == 0:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping "
                        "(target subset reduced to 0)"
                    )
                page_log_lines.append(
                    f"iter={iteration} stop=target_subset_zero coverage={best_cover:.3f}"
                )
                break

            if grow_target_count >= len(eligible):
                target_size_desc = "all scalable photos"
            else:
                target_size_desc = f"smallest {grow_target_count} scalable photos"

            if cfg.debug_ascii:
                print(
                    f"Page {page_num}: iter {iteration}: incoming_coverage={best_cover:.3f}"
                )
                print(
                    f"Page {page_num}: iter {iteration}: scaling {target_size_desc}"
                )

            targeted_ids = set(target_ids)
            no_res_to_scale = [
                photo.id
                for photo in grow_baseline_photos
                if photo.id in targeted_ids
                and _max_scale_to_keep_300_dpi(photo, cfg) <= 1.0
            ]
            dpi_limited = [
                photo.id
                for photo in grow_baseline_photos
                if photo.id in targeted_ids
                and 1.0 < _max_scale_to_keep_300_dpi(photo, cfg) < reverse_scale
            ]
            scale_start = time.perf_counter()
            second_photos, did_scale = _embiggen_photos_to_reverse(
                grow_baseline_photos,
                cfg,
                fixed_cover_for_reflow,
                debug=cfg.debug_ascii,
                page_no=page_num,
                reverse_scale=reverse_scale,
                target_indices=target_ids,
            )
            scale_wall_s = time.perf_counter() - scale_start
            changed_photo_sizes = [
                f"{before.id}=({before.inner_w_px},{before.inner_h_px})->({after.inner_w_px},{after.inner_h_px})"
                for before, after in zip(grow_baseline_photos, second_photos)
                if (
                    after.inner_w_px != before.inner_w_px
                    or after.inner_h_px != before.inner_h_px
                )
            ]
            page_log_lines.append(
                " ".join(
                    [
                        f"iter={iteration}",
                        f"incoming_coverage={best_cover:.3f}",
                        f"target_count={grow_target_count}",
                        f"scale_ratio={reverse_scale:.3f}",
                        f"target={sorted(targeted_ids)}",
                        f"changed={changed_photo_sizes}",
                        f"scale_wall={scale_wall_s:.3f}",
                        f"no_res_to_scale={no_res_to_scale}",
                        f"dpi_limited={dpi_limited}",
                    ]
                )
            )
            if not did_scale:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping (no effective reverse scale)"
                    )
                if not _backoff_after_unsuccessful_grow("no_effective_scale"):
                    break
                continue

            _consume_single_page_solve_timing()
            second_pass = _solve_single_page_with_budget(second_photos, rough_solve_cfg)
            solve_timing = _consume_single_page_solve_timing()
            if solve_timing is not None:
                page_log_lines.append(
                    " ".join(
                        [
                            f"iter={iteration}",
                            f"solve_build_wall={solve_timing.build_s:.3f}",
                            f"solve_wall={solve_timing.solve_s:.3f}",
                            f"solve_total_wall={solve_timing.total_s:.3f}",
                        ]
                    )
                )
            if not second_pass:
                if cfg.debug_ascii:
                    print(f"Page {page_num}: iter {iteration}: rough solve failed")
                if not _backoff_after_unsuccessful_grow(
                    "solve_failed",
                    f"after_scale_ratio={reverse_scale:.3f}",
                ):
                    break
                continue

            post_solve_start = time.perf_counter()
            second_layout = second_pass[0]
            second_cover = calculate_page_coverage(second_layout, cfg)
            layout_records.append(
                _reflow_layout_record(
                    second_layout,
                    cfg,
                    page_num=page_num,
                    stage="reflow_iter_solve",
                    solver="rough",
                    iteration=iteration,
                    scale_ratio=reverse_scale,
                    pass_no=pass_no,
                )
            )
            post_solve_wall_s = time.perf_counter() - post_solve_start
            page_log_lines.append(
                f"iter={iteration} solved_coverage={second_cover:.3f} delta={second_cover - best_cover:+.3f}"
            )
            page_log_lines.append(
                f"iter={iteration} post_solve_wall={post_solve_wall_s:.3f}"
            )
            if cfg.debug_ascii:
                second_delta = second_cover - best_cover
                print(
                    f"Page {page_num}: iter {iteration}: solve={second_cover:.3f} "
                    f"(Δ{second_delta:+.3f} / {second_delta * live_area:+.2f} sq in)"
                )

            if second_cover <= best_cover:
                if cfg.debug_ascii:
                    print(f"Page {page_num}: iter {iteration}: no improvement")
                if not _backoff_after_unsuccessful_grow("no_improvement"):
                    break
                continue

            best_cover = second_cover
            best_layout = second_layout
            best_photos = second_photos
            grow_baseline_photos = second_photos
            last_successful_photos = second_photos
            best_attempt = iteration
            best_phase_label = "grow"
            grow_found_improvement = True

        if not grow_found_improvement and not grow_only:
            entered_shrink_loop = True
            shrinkable_count = sum(
                1
                for photo in page_photos
                if max(photo.inner_w_grid, photo.inner_h_grid) > 1
            )
            max_shrink_target_count = max(1, math.ceil(shrinkable_count / 2))
            live_area_grid = (
                (cfg.page_w_grid - 2 * cfg.page_margin_grid)
                * (cfg.page_h_grid - 2 * cfg.page_margin_grid)
            )
            shrink_target_count = 1
            shrink_iteration = 0
            shrink_found_improvement = False
            consecutive_worse_shrink_solves = 0
            while shrink_target_count <= shrinkable_count:
                shrink_iteration += 1
                if reflow_progress is not None:
                    reflow_progress.set_postfix_str(
                        f"shrink {shrink_iteration}: {best_cover:.3f}"
                    )

                shrink_photos, shrink_target_ids, shrink_changed_sizes, did_shrink = (
                    _shrink_largest_photos_once(page_photos, cfg, shrink_target_count)
                )
                page_log_lines.append(
                    " ".join(
                        [
                            f"shrink={shrink_target_count}",
                            f"incoming_coverage={first_cover:.3f}",
                            f"target={shrink_target_ids}",
                            f"changed={shrink_changed_sizes}",
                        ]
                    )
                )
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: shrink {shrink_target_count}: "
                        f"target={shrink_target_ids}"
                    )

                if not did_shrink:
                    page_log_lines.append(
                        f"shrink={shrink_target_count} stop=no_effective_shrink coverage={best_cover:.3f}"
                    )
                    if shrink_found_improvement:
                        break
                else:
                    max_possible_cover = min(
                        1.0,
                        sum(
                            photo.inner_w_grid * photo.inner_h_grid
                            for photo in shrink_photos
                        )
                        / live_area_grid,
                    )
                    if max_possible_cover <= best_cover:
                        page_log_lines.append(
                            " ".join(
                                [
                                    f"shrink={shrink_target_count}",
                                    "stop=no_overlap_upper_bound",
                                    f"upper_bound={max_possible_cover:.3f}",
                                    f"coverage={best_cover:.3f}",
                                ]
                            )
                        )
                        break
                    _consume_single_page_solve_timing()
                    shrink_pass = _solve_single_page_with_budget(
                        shrink_photos, rough_solve_cfg
                    )
                    solve_timing = _consume_single_page_solve_timing()
                    if solve_timing is not None:
                        page_log_lines.append(
                            " ".join(
                                [
                                    f"shrink={shrink_target_count}",
                                    f"solve_build_wall={solve_timing.build_s:.3f}",
                                    f"solve_wall={solve_timing.solve_s:.3f}",
                                    f"solve_total_wall={solve_timing.total_s:.3f}",
                                ]
                            )
                        )
                    if not shrink_pass:
                        page_log_lines.append(
                            f"shrink={shrink_target_count} solve_failed coverage={best_cover:.3f}"
                        )
                        if shrink_found_improvement:
                            break
                    else:
                        post_solve_start = time.perf_counter()
                        shrink_layout = shrink_pass[0]
                        shrink_cover = calculate_page_coverage(shrink_layout, cfg)
                        layout_records.append(
                            _reflow_layout_record(
                                shrink_layout,
                                cfg,
                                page_num=page_num,
                                stage="shrink_iter_solve",
                                solver="rough",
                                iteration=shrink_iteration,
                                target_count=shrink_target_count,
                                pass_no=pass_no,
                            )
                        )
                        post_solve_wall_s = time.perf_counter() - post_solve_start
                        page_log_lines.append(
                            f"shrink={shrink_target_count} solved_coverage={shrink_cover:.3f} "
                            f"delta={shrink_cover - first_cover:+.3f}"
                        )
                        page_log_lines.append(
                            f"shrink={shrink_target_count} post_solve_wall={post_solve_wall_s:.3f}"
                        )
                        if cfg.debug_ascii:
                            print(
                                f"Page {page_num}: shrink {shrink_target_count}: "
                                f"solve={shrink_cover:.3f} (Δ{shrink_cover - first_cover:+.3f})"
                            )

                        if shrink_cover > best_cover:
                            best_cover = shrink_cover
                            best_layout = shrink_layout
                            best_photos = shrink_photos
                            best_attempt = shrink_iteration
                            best_phase_label = "shrink"
                            shrink_found_improvement = True
                            consecutive_worse_shrink_solves = 0
                        elif shrink_cover < best_cover:
                            consecutive_worse_shrink_solves += 1
                            if shrink_found_improvement:
                                page_log_lines.append(
                                    f"shrink={shrink_target_count} stop=worse_after_improvement coverage={best_cover:.3f}"
                                )
                                break
                            if consecutive_worse_shrink_solves >= 2:
                                page_log_lines.append(
                                    f"shrink={shrink_target_count} stop=two_worse_in_a_row coverage={best_cover:.3f}"
                                )
                                break

                if shrink_target_count >= shrinkable_count:
                    page_log_lines.append(
                        f"shrink={shrink_target_count} stop=all_tried coverage={best_cover:.3f}"
                    )
                    break
                next_shrink_target_count = min(
                    shrinkable_count, shrink_target_count * 2
                )
                if next_shrink_target_count > max_shrink_target_count:
                    page_log_lines.append(
                        f"shrink={shrink_target_count} stop=half_tried coverage={best_cover:.3f}"
                    )
                    break
                shrink_target_count = next_shrink_target_count
        elif grow_only and best_cover < REFLOW_TARGET_COVERAGE:
            page_log_lines.append(
                f"grow_only skipping_shrink coverage={best_cover:.3f}"
            )

    if best_cover >= REFLOW_TARGET_COVERAGE:
        page_log_lines.append(
            f"final_solve skipped; rough_coverage_already_met_target={best_cover:.3f}"
        )
    elif final_solve_time > 0.0:
        final_solve_attempted = True
        if reflow_progress is not None:
            reflow_progress.set_postfix_str(f"final: {best_cover:.3f}")
        _consume_single_page_solve_timing()
        final_pass = _solve_single_page_with_budget(best_photos, final_solve_cfg)
        solve_timing = _consume_single_page_solve_timing()
        if solve_timing is not None:
            page_log_lines.append(
                " ".join(
                    [
                        "final_solve_timing",
                        f"build_wall={solve_timing.build_s:.3f}",
                        f"solve_wall={solve_timing.solve_s:.3f}",
                        f"total_wall={solve_timing.total_s:.3f}",
                    ]
                )
            )
        if final_pass:
            post_solve_start = time.perf_counter()
            best_layout = final_pass[0]
            final_cover = calculate_page_coverage(best_layout, cfg)
            layout_records.append(
                _reflow_layout_record(
                    best_layout,
                    cfg,
                    page_num=page_num,
                    stage="final_solve",
                    solver="final",
                    pass_no=pass_no,
                )
            )
            post_solve_wall_s = time.perf_counter() - post_solve_start
            page_log_lines.append(
                f"final_solve coverage={final_cover:.3f} delta={final_cover - best_cover:+.3f}"
            )
            page_log_lines.append(
                f"final_solve post_solve_wall={post_solve_wall_s:.3f}"
            )
        else:
            page_log_lines.append("final_solve failed; using best pre-final layout")

    output_cover = calculate_page_coverage(best_layout, cfg)
    page_log_lines.append(f"output coverage={output_cover:.3f}")
    return _ReflowPagePassResult(
        layout=best_layout,
        coverage=output_cover,
        photos=best_photos,
        pass_no=pass_no,
        attempt=best_attempt,
        phase_label=best_phase_label,
        entered_shrink_loop=entered_shrink_loop,
        final_solve_attempted=final_solve_attempted,
        log_lines=page_log_lines,
        layout_records=layout_records,
    )


def reflow_pages_with_page_time(
    pages: list[PageLayout],
    photo_lookup: dict[int, Photo],
    cfg: Config,
    on_committed_page: Optional[Callable[[PageLayout, int], None]] = None,
    page_time: float | None = None,
    rough_time: float | None = None,
    log_dir: Path | None = None,
    page_index_offset: int = 0,
    page_numbers: list[int] | None = None,
) -> list[PageLayout]:
    """Run an iterative re-solve pass then one final solve."""
    import copy

    if not pages:
        return pages

    final_solve_time = cfg.page_time if page_time is None else page_time
    rough_solve_time = cfg.page_time if rough_time is None else rough_time

    target_pages = pages
    refined: list[PageLayout] = []
    shrink_loop_pages = 0
    double_plan_time_pages = 0
    final_solve_needed_pages = 0
    shrink_best_iterations: list[int] = []
    source_counts = {
        "Incoming": 0,
        "Grow": 0,
        "Shrink": 0,
        "Grow 2x": 0,
        "Shrink 2x": 0,
    }

    def _source_label(result: _ReflowPagePassResult) -> str:
        if result.phase_label == "grow":
            return "Grow" if result.pass_no == 1 else "Grow 2x"
        if result.phase_label == "shrink":
            return "Shrink" if result.pass_no == 1 else "Shrink 2x"
        return "Incoming"

    def _emit(page: PageLayout) -> None:
        refined.append(page)
        if on_committed_page is not None:
            if page_numbers is not None:
                on_committed_page(page, page_numbers[len(refined) - 1] - 1)
            else:
                on_committed_page(page, len(refined) - 1)

    if final_solve_time <= 0 and rough_solve_time <= 0:
        for idx, page in enumerate(pages):
            _emit(page)
        return pages

    show_reflow_progress = not cfg.debug_ascii
    reflow_progress = None
    if show_reflow_progress:
        reflow_progress = _tqdm(
            target_pages,
            total=len(target_pages),
            desc="Final reflow",
            unit="page",
        )
        iter_pages: Iterable[PageLayout] = reflow_progress
    else:
        iter_pages = target_pages

    for local_page_num, page in enumerate(iter_pages, start=1):
        page_num = (
            page_numbers[local_page_num - 1]
            if page_numbers is not None
            else page_index_offset + local_page_num
        )
        page_log_lines = [f"page={page_num:04d}"]
        layout_records: list[dict[str, Any]] = []
        is_last_page = (
            page_num == max(page_numbers)
            if page_numbers is not None
            else local_page_num == len(target_pages)
        )
        if not page.placements:
            page_log_lines.append("incoming_layout=empty")
            if log_dir is not None:
                _write_reflow_page_logs(
                    log_dir,
                    page_num=page_num,
                    lines=page_log_lines,
                    layout_records=layout_records,
                )
            _emit(page)
            continue

        page_photos = []
        for pl in page.placements:
            photo = photo_lookup.get(pl.photo_id)
            if photo is None:
                break
            page_photos.append(photo)

        if len(page_photos) != len(page.placements):
            page_log_lines.append("incoming_layout=skipped missing_photo_lookup")
            if log_dir is not None:
                _write_reflow_page_logs(
                    log_dir,
                    page_num=page_num,
                    lines=page_log_lines,
                    layout_records=layout_records,
                )
            _emit(page)
            continue

        reflow_seed_page = page
        reflow_seed_photos = page_photos
        grow_only = False
        if is_last_page and len(target_pages) > 1 and page_photos:
            last_page_bootstrap = _bootstrap_last_page_binpack_growth(
                page_photos, cfg, page_num
            )
            if last_page_bootstrap is None:
                page_log_lines.append("last_page_binpack seed=failed")
            else:
                page_log_lines.extend(last_page_bootstrap.log_lines)
                layout_records.extend(last_page_bootstrap.layout_records)
                if last_page_bootstrap.dpi_limited:
                    source_counts["Grow"] += 1
                    if log_dir is not None:
                        _write_reflow_page_logs(
                            log_dir,
                            page_num=page_num,
                            lines=page_log_lines,
                            layout_records=layout_records,
                        )
                    _emit(last_page_bootstrap.layout)
                    continue
                reflow_seed_page = last_page_bootstrap.layout
                reflow_seed_photos = last_page_bootstrap.photos
                grow_only = True

        first_pass = _run_reflow_page_pass(
            reflow_seed_page,
            reflow_seed_photos,
            cfg,
            page_num=page_num,
            rough_solve_time=rough_solve_time,
            final_solve_time=final_solve_time,
            reflow_progress=reflow_progress,
            pass_no=1,
            grow_only=grow_only,
        )
        page_log_lines.extend(first_pass.log_lines)
        layout_records.extend(first_pass.layout_records)
        best_result = first_pass
        if first_pass.entered_shrink_loop:
            shrink_loop_pages += 1
        final_solve_attempted_for_page = first_pass.final_solve_attempted

        if first_pass.coverage < REFLOW_TARGET_COVERAGE:
            double_plan_time_pages += 1
            retry_rough_time = rough_solve_time
            retry_final_time = final_solve_time
            retry_cfg = copy.copy(cfg)
            retry_cfg.face_safe_in = 0.0
            retry_cfg.overlap_max = clamp(retry_cfg.overlap_max * 1.5, 0.0, 0.95)
            page_log_lines.append(
                " ".join(
                    [
                        "retry_after_final_solve",
                        f"coverage={first_pass.coverage:.3f}",
                        f"rough_time={retry_rough_time:.3f}",
                        f"final_time={retry_final_time:.3f}",
                        f"face_safe_in={retry_cfg.face_safe_in:.3f}",
                        f"overlap_max={retry_cfg.overlap_max:.3f}",
                    ]
                )
            )
            retry_pass = _run_reflow_page_pass(
                reflow_seed_page,
                reflow_seed_photos,
                retry_cfg,
                page_num=page_num,
                rough_solve_time=retry_rough_time,
                final_solve_time=retry_final_time,
                reflow_progress=reflow_progress,
                pass_no=2,
                grow_only=grow_only,
            )
            page_log_lines.extend(retry_pass.log_lines)
            layout_records.extend(retry_pass.layout_records)
            final_solve_attempted_for_page = (
                final_solve_attempted_for_page or retry_pass.final_solve_attempted
            )
            if retry_pass.coverage > first_pass.coverage:
                best_result = retry_pass
                page_log_lines.append(
                    f"retry_selected=pass2 coverage={retry_pass.coverage:.3f}"
                )
            else:
                page_log_lines.append(
                    f"retry_selected=pass1 coverage={first_pass.coverage:.3f}"
                )
        if final_solve_attempted_for_page:
            final_solve_needed_pages += 1

        if (
            reflow_progress is not None
            and best_result.attempt > 0
            and best_result.phase_label is not None
        ):
            reflow_progress.set_postfix_str(
                f"{best_result.phase_label} {best_result.attempt}: {best_result.coverage:.3f}"
            )
        if log_dir is not None:
            _write_reflow_page_logs(
                log_dir,
                page_num=page_num,
                lines=page_log_lines,
                layout_records=layout_records,
            )

        source_counts[_source_label(best_result)] += 1
        if best_result.phase_label == "shrink":
            shrink_best_iterations.append(best_result.attempt)
        _emit(best_result.layout)

    if reflow_progress is not None:
        reflow_progress.close()

    print(
        (
            "final reflow stats: "
            f"shrink_loop_pages={shrink_loop_pages} "
            f"double_plan_time_pages={double_plan_time_pages}"
        ),
        file=sys.stderr,
    )
    print("final reflow source chart:", file=sys.stderr)
    max_count = max(source_counts.values()) if source_counts else 0
    bar_width = 24
    for label in ["Incoming", "Grow", "Shrink", "Grow 2x", "Shrink 2x"]:
        count = source_counts[label]
        bar_len = 0 if max_count == 0 else math.ceil((count / max_count) * bar_width)
        print(
            f"{label:<9} {'#' * bar_len} ({count})",
            file=sys.stderr,
        )
    if shrink_best_iterations:
        print(
            "final reflow shrink-best iterations: "
            + ",".join(str(iteration) for iteration in shrink_best_iterations),
            file=sys.stderr,
        )
    print(
        f"final reflow final-solve-needed: {final_solve_needed_pages}",
        file=sys.stderr,
    )

    return refined


def field_names(obj):
    import dataclasses

    return [f.name for f in dataclasses.fields(obj)]


@dataclass
class _SinglePagePoolSolveResult:
    page: PageLayout
    selected_photo_ids: set[int]


def _photo_day(photo: Photo) -> dt.date:
    return photo.day if photo.day is not None else photo.capture_dt.date()


def _build_day_chunks(
    photos: list[Photo], max_photos_per_day: int = 5
) -> list[list[Photo]]:
    if max_photos_per_day <= 0:
        raise ValueError("max_photos_per_day must be > 0")

    sorted_photos = _sort_photos(photos)
    chunks: list[list[Photo]] = []

    i = 0
    while i < len(sorted_photos):
        day = _photo_day(sorted_photos[i])
        j = i
        while j < len(sorted_photos) and _photo_day(sorted_photos[j]) == day:
            j += 1

        day_photos = sorted_photos[i:j]
        k = 0
        while k < len(day_photos):
            chunks.append(day_photos[k : k + max_photos_per_day])
            k += max_photos_per_day
        i = j

    return chunks


def _debug_pool_progress(cfg: Config, message: str) -> None:
    if cfg.debug_ascii:
        print(f"[plan] {message}", file=sys.stderr)


def _solve_single_page_pool_fit_only(
    photos: list[Photo],
    cfg: Config,
    *,
    seed: int,
    require_all: bool = False,
    force_selected_ids: Optional[set[int]] = None,
    required_photo_ids: Optional[set[int]] = None,
    satisfy_photo_ids: Optional[set[int]] = None,
) -> Optional[_SinglePagePoolSolveResult]:
    if not photos:
        return _SinglePagePoolSolveResult(
            page=PageLayout(placements=[]), selected_photo_ids=set()
        )

    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    page_w = cfg.page_w_grid
    page_h = cfg.page_h_grid
    m = cfg.off_page_margin_grid
    lm = cfg.page_margin_grid

    x = [model.NewIntVar(-m, page_w + m, f"x_{i}") for i in range(len(photos))]
    y = [model.NewIntVar(-m, page_h + m, f"y_{i}") for i in range(len(photos))]
    use = [model.NewBoolVar(f"use_{i}") for i in range(len(photos))]

    if require_all:
        for u in use:
            model.Add(u == 1)

    required_ids = set(required_photo_ids or set())
    if force_selected_ids:
        required_ids.update(force_selected_ids)
    if required_ids:
        for i, p in enumerate(photos):
            if p.id in required_ids:
                model.Add(use[i] == 1)

    def _equiv_and(out: Any, lits: list[Any]) -> None:
        model.AddBoolAnd(lits).OnlyEnforceIf(out)
        model.AddBoolOr([lit.Not() for lit in lits]).OnlyEnforceIf(out.Not())

    ij_areas: dict[tuple[int, int], Any] = {}
    areas_outside: list[Any] = []

    live_x1, live_y1 = lm, lm
    live_x2, live_y2 = page_w - lm, page_h - lm
    for i, p1 in enumerate(photos):
        vis = _add_live_intersection_and_area_outside(
            model,
            x_var=x[i],
            y_var=y[i],
            inner_w=p1.inner_w_grid,
            inner_h=p1.inner_h_grid,
            page_w=page_w,
            page_h=page_h,
            page_margin=lm,
            name_suffix=str(i),
            active_lit=use[i],
        )
        ix_start = vis.ix_start
        iy_start = vis.iy_start
        areas_outside.append(vis.area_outside)

        _add_face_safe_bounds(
            model,
            ix_start=ix_start,
            iy_start=iy_start,
            face_rects_grid=p1.face_rects_grid,
            face_safe_grid=cfg.face_safe_grid,
            page_w=page_w,
            page_h=page_h,
            active_lit=use[i],
        )

        for j, p2 in enumerate(photos):
            if i <= j:
                continue

            both_used = model.NewBoolVar(f"both_used_{i}_{j}")
            _equiv_and(both_used, [use[i], use[j]])

            jx_start = x[j]
            jy_start = y[j]

            for fr in p2.face_rects_grid:
                safe_r = fr.expanded(cfg.face_safe_grid)
                b_left = model.NewBoolVar(f"fbl_{i}_{j}")
                model.Add(
                    x[i] + p1.inner_w_grid <= x[j] + safe_r.x
                ).OnlyEnforceIf([both_used, b_left])
                b_right = model.NewBoolVar(f"fbr_{i}_{j}")
                model.Add(x[i] >= x[j] + safe_r.x2).OnlyEnforceIf(
                    [both_used, b_right]
                )
                b_top = model.NewBoolVar(f"fbt_{i}_{j}")
                model.Add(
                    y[i] + p1.inner_h_grid <= y[j] + safe_r.y
                ).OnlyEnforceIf([both_used, b_top])
                b_bottom = model.NewBoolVar(f"fbb_{i}_{j}")
                model.Add(y[i] >= y[j] + safe_r.y2).OnlyEnforceIf(
                    [both_used, b_bottom]
                )
                model.AddBoolOr([b_left, b_right, b_top, b_bottom]).OnlyEnforceIf(
                    both_used
                )

            ix2_start = x[j]
            iy2_start = y[j]
            ij_area = _add_pairwise_ij_area(
                model,
                ix_start=x[i],
                iy_start=y[i],
                i_inner_w=p1.inner_w_grid,
                i_inner_h=p1.inner_h_grid,
                jx_start=ix2_start,
                jy_start=iy2_start,
                j_inner_w=p2.inner_w_grid,
                j_inner_h=p2.inner_h_grid,
                m=m,
                page_w=page_w,
                page_h=page_h,
                name_suffix=f"{i}_{j}",
                active_lit=both_used,
            )
            ij_areas[(i, j)] = ij_area

    _add_overlap_limit_constraints(
        model,
        photos=photos,
        cfg=cfg,
        areas_outside=areas_outside,
        ij_areas=ij_areas,
        use=use,
    )

    selected_count_var = model.NewIntVar(0, len(photos), "selected_count_pool")
    model.Add(selected_count_var == sum(use))
    model.Maximize(selected_count_var)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.page_time
    solver.parameters.random_seed = seed
    satisfy_ids = set(satisfy_photo_ids or set())
    satisfy_indices = [i for i, p in enumerate(photos) if p.id in satisfy_ids]

    callback = None
    if satisfy_indices:

        class _SatisfyPhotosCallback(cp_model.CpSolverSolutionCallback):
            def __init__(self, use_vars: list[Any], satisfy_var_indices: list[int]):
                cp_model.CpSolverSolutionCallback.__init__(self)
                self._use_vars = use_vars
                self._satisfy_var_indices = satisfy_var_indices

            def on_solution_callback(self) -> None:
                if all(self.Value(self._use_vars[idx]) for idx in self._satisfy_var_indices):
                    self.StopSearch()

        callback = _SatisfyPhotosCallback(use, satisfy_indices)
    if callback is not None:
        status = solver.Solve(model, callback)
    else:
        status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    selected_count = sum(solver.Value(u) for u in use)
    if require_all and selected_count != len(photos):
        return None
    if selected_count == 0:
        return None

    selected_indices = [i for i in range(len(photos)) if solver.Value(use[i]) == 1]
    page_state = PageState(cfg=cfg)
    selected_photo_ids: set[int] = set()

    for i in selected_indices:
        photo = photos[i]
        px = solver.Value(x[i])
        py = solver.Value(y[i])
        res = _placement_valid(photo, page_state, px, py, return_reason=True)
        if isinstance(res, tuple):
            _, reason = res
            raise RuntimeError(
                f"Single-page pool reconstruction failed for {photo.path} "
                f"(photo_id={photo.id}): {reason}"
            )
        placement = res
        add_placement_to_page(page_state, placement)
        selected_photo_ids.add(photo.id)

    return _SinglePagePoolSolveResult(
        page=PageLayout(placements=page_state.placements),
        selected_photo_ids=selected_photo_ids,
    )


def plan_pages_for_photos(
    photos: list[Photo],
    cfg: Config,
    seed: int,
    pinned_photo_ids: Optional[set[int]] = None,
    max_pages: int | None = None,
    on_committed_page: Optional[Callable[[PageLayout, int], None]] = None,
    on_rough_attempt: Optional[Callable[[dict[str, Any]], None]] = None,
    page_index_offset: int = 0,
) -> list[PageLayout]:
    if not photos:
        return []

    if max_pages is not None and max_pages < 1:
        return []

    from photobook.lower_bound import solve_pages_lower_bound

    remaining = _sort_photos(photos)
    pages: list[PageLayout] = []
    pinned_remaining = set(pinned_photo_ids or set())
    solve_idx = 0
    progress_enabled = not cfg.debug_ascii
    overall_progress = None

    _debug_pool_progress(cfg, f"start planning: photos={len(remaining)}")

    if progress_enabled:
        overall_progress = _tqdm(
            total=len(remaining),
            desc="Photos Planned",
            unit="photo",
        )

    try:
        while remaining and (max_pages is None or len(pages) < max_pages):
            page_no = page_index_offset + len(pages) + 1
            page_progress = None
            if progress_enabled:
                page_progress = _tqdm(
                    total=0,
                    desc=f"Page {page_no}",
                    unit="photo",
                    leave=False,
                )
                page_progress.set_postfix(
                    attempt=0,
                )
                page_attempt = 0
            try:
                lb_pages = solve_pages_lower_bound(
                    remaining,
                    cfg,
                    max_pages=1,
                    page_index_offset=page_index_offset + len(pages),
                )
                solve_idx += 1

                assert lb_pages, (
                    f"page {page_no}: lower bound produced no page "
                    f"(remaining={len(remaining)}, first_photo_id={remaining[0].id})"
                )

                lb_ids = {pl.photo_id for pl in lb_pages[0].placements}
                assert lb_ids, (
                    f"page {page_no}: lower bound selected no photos "
                    f"(remaining={len(remaining)}, first_photo_id={remaining[0].id})"
                )

                day_chunks = _build_day_chunks(remaining, max_photos_per_day=5)
                fully_covered_end = -1
                optional_idx = -1
                for idx, chunk in enumerate(day_chunks):
                    if not chunk:
                        continue

                    chunk_ids = {p.id for p in chunk}
                    lb_hits = lb_ids.intersection(chunk_ids)
                    if not lb_hits:
                        break
                    if lb_hits == chunk_ids:
                        fully_covered_end = idx
                    else:
                        optional_idx = idx
                        break

                assert fully_covered_end >= 0 or optional_idx >= 0, (
                    f"page {page_no}: lower bound did not intersect first day chunk "
                    f"(lb_selected={len(lb_ids)}, "
                    f"first_chunk_size={len(day_chunks[0]) if day_chunks else 0}, "
                    f"first_chunk_ids={[p.id for p in day_chunks[0]] if day_chunks else []}, "
                    f"lb_ids_sample={sorted(lb_ids)[:20]})"
                )

                if optional_idx < 0:
                    optional_idx = fully_covered_end + 1

                required_end = fully_covered_end
                lb_end = (
                    optional_idx + 1 if optional_idx >= 0 else fully_covered_end + 1
                )
                _debug_pool_progress(
                    cfg,
                    (
                        f"page {page_no}: lower-bound spans chunks 1..{lb_end} "
                        f"({len(lb_ids)} selected), required_chunks={required_end + 1}, "
                        f"optional_chunk={optional_idx + 1}"
                    ),
                )

                forced = pinned_remaining if not pages and pinned_remaining else None
                solved = None
                best_solved: _SinglePagePoolSolveResult | None = None

                def _lower_bound_fallback() -> _SinglePagePoolSolveResult:
                    nonlocal solve_idx
                    lb_fallback = solve_pages_lower_bound(
                        remaining,
                        cfg,
                        max_pages=1,
                    )
                    solve_idx += 1
                    if not lb_fallback:
                        raise RuntimeError(
                            "Page solver failed to find a feasible page and "
                            "lower-bound fallback is unavailable"
                        )

                    lb_page = lb_fallback[0]
                    lb_selected_ids = {p.photo_id for p in lb_page.placements}
                    if not lb_selected_ids:
                        raise RuntimeError(
                            "Page solver failed and lower-bound fallback selected no photos"
                        )
                    return _SinglePagePoolSolveResult(
                        page=lb_page,
                        selected_photo_ids=lb_selected_ids,
                    )

                while True:
                    optional_idx = required_end + 1
                    required_pool = [photo for chunk in day_chunks[: required_end + 1] for photo in chunk]
                    optional_pool: list[Photo] = []
                    if optional_idx < len(day_chunks):
                        optional_pool = day_chunks[optional_idx]

                    solve_pool = required_pool + optional_pool
                    required_ids = {p.id for p in required_pool}
                    optional_ids = {p.id for p in optional_pool}
                    solve_cfg = cfg
                    page_attempt += 1
                    solve_attempt = solve_idx
                    _debug_pool_progress(
                        cfg,
                        (
                            f"page {page_no} solve attempt #{page_attempt}: "
                            f"required_chunks={required_end + 1} "
                            f"optional_chunks={[optional_idx + 1] if optional_pool else []} "
                            f"required={len(required_ids)} optional={len(optional_pool)} "
                            f"forced={len(forced) if forced is not None else 0} "
                            f"solver_time={solve_cfg.page_time:.3f} "
                            f"seed={seed + solve_attempt}"
                        ),
                    )
                    if page_progress is not None:
                        page_progress.total = len(solve_pool)
                        page_progress.set_postfix(
                            attempt=page_attempt,
                        )
                        page_progress.refresh()

                    solve_start = time.perf_counter()
                    solved = _solve_single_page_pool_fit_only(
                        solve_pool,
                        solve_cfg,
                        seed=seed + solve_attempt,
                        force_selected_ids=forced,
                        required_photo_ids=required_ids,
                        satisfy_photo_ids=optional_ids,
                    )
                    solve_duration = time.perf_counter() - solve_start
                    solve_idx += 1
                    rough_record = {
                        "type": "attempt",
                        "ts": dt.datetime.utcnow().isoformat() + "Z",
                        "page_no": page_no,
                        "solve_attempt": solve_attempt,
                        "seed": seed + solve_attempt,
                        "required_chunks": required_end + 1,
                        "optional_chunks": [optional_idx + 1] if optional_pool else [],
                        "required_count": len(required_ids),
                        "optional_count": len(optional_pool),
                        "forced_count": len(forced) if forced is not None else 0,
                        "page_time": solve_cfg.page_time,
                        "duration_s": solve_duration,
                        "selected_count": 0,
                    }

                    if solved is None:
                        rough_record["result"] = "failed"
                        if on_rough_attempt is not None:
                            on_rough_attempt(rough_record)
                        _debug_pool_progress(
                            cfg,
                            f"solver failed: page={page_no} pool_size={len(solve_pool)}",
                        )
                        if best_solved is not None:
                            _debug_pool_progress(
                                cfg,
                                f"page {page_no}: reusing best prior solve after failure",
                            )
                            solved = best_solved
                        else:
                            solved = _lower_bound_fallback()
                        break

                    selected_ids = solved.selected_photo_ids
                    if not selected_ids:
                        raise RuntimeError("Page solver produced empty selection")
                    rough_record["selected_count"] = len(selected_ids)
                    rough_record["result"] = "success"
                    if on_rough_attempt is not None:
                        on_rough_attempt(rough_record)
                    best_solved = solved
                    if page_progress is not None:
                        selected_count = len(selected_ids)
                        if selected_count > page_progress.total:
                            page_progress.total = selected_count
                        if selected_count > page_progress.n:
                            page_progress.update(selected_count - page_progress.n)
                        page_progress.set_postfix(
                            attempt=page_attempt,
                        )

                    optional_placed = (
                        not optional_pool
                        or all(photo.id in selected_ids for photo in optional_pool)
                    )
                    if optional_pool and optional_placed:
                        _debug_pool_progress(
                            cfg,
                            (
                                f"page {page_no}: optional block {optional_idx + 1} "
                                f"fully placed (size={len(optional_pool)}); "
                                "expanding window"
                            ),
                        )
                    elif optional_pool:
                        placed = sum(1 for photo in optional_pool if photo.id in selected_ids)
                        _debug_pool_progress(
                            cfg,
                            (
                                f"page {page_no}: optional block {optional_idx + 1} "
                                f"partially placed ({placed}/{len(optional_pool)}); "
                                "carrying remaining to next page"
                            ),
                        )
                    if optional_pool and optional_placed and (optional_idx + 1 < len(day_chunks)):
                        required_end += 1
                        continue
                    break

                if solved is None:
                    raise RuntimeError("Page solver produced no result")

                selected_ids = solved.selected_photo_ids
                remaining_after_page = [
                    photo for photo in remaining if photo.id not in selected_ids
                ]
                if len(remaining_after_page) == 1:
                    singleton_leftover = remaining_after_page[0]
                    retry_pool = [
                        photo
                        for photo in remaining
                        if photo.id in selected_ids or photo.id == singleton_leftover.id
                    ]
                    retry_pool = [
                        _shrink_page_photo_by_ratio(photo, cfg, 0.9)
                        for photo in retry_pool
                    ]
                    retry_attempt = solve_idx
                    retry_seed = seed + retry_attempt
                    _debug_pool_progress(
                        cfg,
                        (
                            f"page {page_no}: singleton retry attempt with "
                            f"{len(retry_pool)} photos after 10% shrink "
                            f"(leftover={singleton_leftover.id}, seed={retry_seed})"
                        ),
                    )
                    retry_start = time.perf_counter()
                    retry_solved = _solve_single_page_pool_fit_only(
                        retry_pool,
                        cfg,
                        seed=retry_seed,
                        require_all=True,
                    )
                    retry_duration = time.perf_counter() - retry_start
                    solve_idx += 1
                    retry_record = {
                        "type": "singleton_retry",
                        "ts": dt.datetime.utcnow().isoformat() + "Z",
                        "page_no": page_no,
                        "solve_attempt": retry_attempt,
                        "seed": retry_seed,
                        "page_time": cfg.page_time,
                        "duration_s": retry_duration,
                        "selected_count": 0,
                        "leftover_photo_id": singleton_leftover.id,
                        "retry_pool_count": len(retry_pool),
                        "scale_factor": 0.9,
                    }
                    if retry_solved is not None:
                        retry_record["selected_count"] = len(
                            retry_solved.selected_photo_ids
                        )
                    if (
                        retry_solved is not None
                        and retry_solved.selected_photo_ids
                        == {photo.id for photo in retry_pool}
                    ):
                        solved = retry_solved
                        selected_ids = solved.selected_photo_ids
                        remaining_after_page = []
                        retry_record["result"] = "accepted"
                        _debug_pool_progress(
                            cfg,
                            (
                                f"page {page_no}: singleton retry accepted; "
                                f"absorbed leftover photo {singleton_leftover.id}"
                            ),
                        )
                    else:
                        retry_record["result"] = "rejected"
                        _debug_pool_progress(
                            cfg,
                            (
                                f"page {page_no}: singleton retry rejected; "
                                f"keeping original selection and leftover photo "
                                f"{singleton_leftover.id} for next page"
                            ),
                        )
                    if on_rough_attempt is not None:
                        on_rough_attempt(retry_record)

                pages.append(solved.page)
                if on_committed_page is not None:
                    on_committed_page(
                        solved.page, page_index_offset + len(pages) - 1
                    )
                _debug_pool_progress(
                    cfg,
                    (
                        f"committed page {page_no}: selected={len(selected_ids)} "
                        f"required_chunks={required_end + 1}"
                    ),
                )
                pinned_remaining.difference_update(selected_ids)
                remaining = remaining_after_page
                _debug_pool_progress(
                    cfg,
                    f"remaining after page {page_no}: {len(remaining)} photos",
                )
                if page_progress is not None:
                    page_progress.set_postfix(
                        attempt=page_attempt,
                    )
                if overall_progress is not None:
                    overall_progress.update(len(selected_ids))
            finally:
                if page_progress is not None:
                    page_progress.close()
    finally:
        if overall_progress is not None:
            overall_progress.close()

    return pages


# --------------------------- Rendering ---------------------------


def compute_render_offset(
    placement: Placement,
    actual_inner_w_px: float,
    actual_inner_h_px: float,
    page_number: int,
    dpi: int,
) -> tuple[float, float]:
    """Compute pixel offset to justify a rendered photo within its grid box.

    The placed grid box is snapped to the layout grid, but the rendered photo may be
    smaller due to render-time sizing. Odd-numbered pages keep that slack on the right
    so the photo sits lower-left in its grid box. Even-numbered pages keep the slack on
    the left so the photo sits lower-right. Vertical slack is always kept at the top so
    the photo sits on the bottom edge of its grid box.

    Args:
        placement: The placement with outer/inner GridRects
        actual_inner_w_px: Actual photo width in pixels (before grid snapping)
        actual_inner_h_px: Actual photo height in pixels (before grid snapping)
        page_number: One-based page number used to decide left/right justification
        dpi: Dots per inch for pixel conversion

    Returns:
        (offset_x_px, offset_y_px): Pixel offsets to add to the render position.
        Positive x shifts move the photo right within its box. Positive y shifts move
        the photo down within its box.
    """
    from photobook.rect import grid_to_pixels

    # Grid-snapped inner dimensions in pixels
    grid_inner_w_px = grid_to_pixels(placement.inner.w, dpi)
    grid_inner_h_px = grid_to_pixels(placement.inner.h, dpi)
    slack_x_px = grid_inner_w_px - actual_inner_w_px
    slack_y_px = grid_inner_h_px - actual_inner_h_px

    offset_x_px = 0 if page_number % 2 == 1 else slack_x_px
    offset_y_px = slack_y_px

    return offset_x_px, offset_y_px


def _composite_page_gpu(pg: PageLayout, cfg: Config, nj: Any, cp: Any, page_number: int) -> Any:
    from PIL import Image, ImageOps

    from photobook.rect import grid_to_pixels

    Wpx = int(round(cfg.page_w_in * cfg.dpi))
    Hpx = int(round(cfg.page_h_in * cfg.dpi))
    pm_px = int(round(cfg.page_margin_in * cfg.dpi))

    canvas = cp.full((Hpx, Wpx, 3), 255, dtype=cp.uint8)

    for pl in pg.placements:
        iw_px = pl.inner_w_px if pl.inner_w_px > 0 else grid_to_pixels(pl.inner.w, cfg.dpi)
        ih_px = pl.inner_h_px if pl.inner_h_px > 0 else grid_to_pixels(pl.inner.h, cfg.dpi)

        edge_offset_x, edge_offset_y = compute_render_offset(
            pl, iw_px, ih_px, page_number, cfg.dpi
        )

        ix = grid_to_pixels(pl.inner.x, cfg.dpi) + edge_offset_x
        iy = grid_to_pixels(pl.inner.y, cfg.dpi) + edge_offset_y
        ix_px = int(ix + 0.5)
        iy_px = int(iy + 0.5)
        render_margin_px = cfg.margin_in * cfg.dpi
        box_left_px = int(ix - render_margin_px + 0.5)
        box_top_px = int(iy - render_margin_px + 0.5)
        box_right_px = int(ix + iw_px + render_margin_px + 0.5)
        box_bottom_px = int(iy + ih_px + render_margin_px + 0.5)

        box_y1, box_y2 = max(0, box_top_px), min(Hpx, box_bottom_px)
        box_x1, box_x2 = max(0, box_left_px), min(Wpx, box_right_px)
        if box_y2 > box_y1 and box_x2 > box_x1:
            canvas[box_y1:box_y2, box_x1:box_x2] = 255

        raw_bytes = Path(pl.path).read_bytes()
        img_gpu = nj.decode(raw_bytes)
        im = Image.fromarray(cp.asnumpy(img_gpu))
        im = ImageOps.exif_transpose(im).convert("RGB")

        if pl.crop_w > 0 and pl.crop_h > 0:
            im = im.crop((pl.crop_x, pl.crop_y, pl.crop_x + pl.crop_w, pl.crop_y + pl.crop_h))

        im = im.resize((iw_px, ih_px), resample=Image.Resampling.BILINEAR)
        img_resized_gpu = cp.asarray(im)

        y1, y2 = max(0, iy_px), min(Hpx, iy_px + ih_px)
        x1, x2 = max(0, ix_px), min(Wpx, ix_px + iw_px)
        if y2 > y1 and x2 > x1:
            src_y1 = y1 - iy_px
            src_y2 = src_y1 + (y2 - y1)
            src_x1 = x1 - ix_px
            src_x2 = src_x1 + (x2 - x1)
            canvas[y1:y2, x1:x2] = img_resized_gpu[src_y1:src_y2, src_x1:src_x2]

    if pm_px > 0:
        canvas[:pm_px, :] = 255
        canvas[Hpx - pm_px :, :] = 255
        canvas[:, :pm_px] = 255
        canvas[:, Wpx - pm_px :] = 255

    if cfg.debug_overlay:
        face_fill = cp.array([128, 0, 128], dtype=cp.uint8)
        for pl in pg.placements:
            iw_px = pl.inner_w_px if pl.inner_w_px > 0 else grid_to_pixels(pl.inner.w, cfg.dpi)
            ih_px = pl.inner_h_px if pl.inner_h_px > 0 else grid_to_pixels(pl.inner.h, cfg.dpi)
            edge_offset_x, edge_offset_y = compute_render_offset(
                pl, iw_px, ih_px, page_number, cfg.dpi
            )
            for fr in pl.face_safe_rects_page:
                fx = grid_to_pixels(fr.x, cfg.dpi) + edge_offset_x
                fy = grid_to_pixels(fr.y, cfg.dpi) + edge_offset_y
                fw = grid_to_pixels(fr.w, cfg.dpi)
                fh = grid_to_pixels(fr.h, cfg.dpi)
                fx_px = int(fx + 0.5)
                fy_px = int(fy + 0.5)
                canvas[fy_px : fy_px + fh, fx_px : fx_px + fw] = (
                    (canvas[fy_px : fy_px + fh, fx_px : fx_px + fw].astype(cp.uint16) * 6)
                    + (face_fill.astype(cp.uint16) * 4)
                ) // 10

    return canvas


def render_pages_gpu(
    pages: list[PageLayout],
    cfg: Config,
    out_jpg_dir: Optional[Path] = None,
    out_pdf: Optional[Path] = None,
    start_index: int = 0,
) -> None:
    import cupy as cp
    import nvjpeg
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas as rl_canvas

    if out_jpg_dir is None and out_pdf is None:
        return

    if out_jpg_dir is not None:
        out_jpg_dir.mkdir(parents=True, exist_ok=True)
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)

    nj = nvjpeg.NvJpeg()

    pdf_canvas = None
    Wpt = cfg.page_w_in * 72.0
    Hpt = cfg.page_h_in * 72.0
    if out_pdf is not None:
        pdf_canvas = rl_canvas.Canvas(str(out_pdf), pagesize=(Wpt, Hpt))

    for idx, pg in enumerate(tqdm(pages, desc="Render: GPU", unit="page")):
        page_idx = start_index + idx
        canvas = _composite_page_gpu(pg, cfg, nj, cp, page_idx + 1)
        page_np = cp.asnumpy(canvas)

        if out_jpg_dir is not None:
            out_path = out_jpg_dir / f"page_{page_idx:04d}.jpg"
            jpg_encoded = nj.encode(page_np)
            with open(out_path, "wb") as f:
                f.write(jpg_encoded)

        if pdf_canvas is not None:
            page_im = Image.fromarray(page_np)
            pdf_canvas.drawImage(ImageReader(page_im), 0, 0, width=Wpt, height=Hpt, mask="auto")
            pdf_canvas.showPage()

    if pdf_canvas is not None:
        pdf_canvas.save()


def render_gpu_jpg_pages(
    pages: list[PageLayout],
    cfg: Config,
    out_dir: Path,
    start_index: int = 0,
) -> None:
    render_pages_gpu(pages, cfg, out_jpg_dir=out_dir, start_index=start_index)


def render_ascii_debug(pages: list[PageLayout], cfg: Config) -> None:
    """Print an ASCII representation of each page's grid."""
    for idx, pg in enumerate(pages):
        page_coverage = calculate_page_coverage(pg, cfg)
        print(f"\n--- PAGE {idx:04d} --- coverage={page_coverage:.3f}")
        m = cfg.off_page_margin_grid
        W, H = cfg.page_w_grid, cfg.page_h_grid
        pm = cfg.page_margin_grid

        # Canvas dimensions
        canvas_w = W + 2 * m
        canvas_h = H + 2 * m

        # Initialize grid buffer with outside-page marker
        grid: list[list[str]] = [[chr(183)] * canvas_w for _ in range(canvas_h)]

        # Helper to convert page coords to canvas coords
        def to_canvas(px: int, py: int) -> tuple[int, int]:
            return (px + m, py + m)

        # Layer 1: Page margin area (inside page but outside live area)
        for py in range(H):
            for px in range(W):
                is_in_live = pm <= px < (W - pm) and pm <= py < (H - pm)
                if not is_in_live:
                    cx, cy = to_canvas(px, py)
                    grid[cy][cx] = " "

        # Unified Layering: Iterate placements (Z-order) and draw components
        for i, pl in enumerate(pg.placements):
            ox, oy = pl.outer.x, pl.outer.y
            ox2, oy2 = pl.outer.x2 - 1, pl.outer.y2 - 1
            fill_char = f"{i:X}" if i < 16 else "█"

            for py in range(pl.outer.y, pl.outer.y2):
                for px in range(pl.outer.x, pl.outer.x2):
                    cx, cy = to_canvas(px, py)
                    if not (0 <= cx < canvas_w and 0 <= cy < canvas_h):
                        continue

                    # 1. Determine base character for this placement (Border vs Fill)
                    char = None
                    if px == ox and py == oy:
                        char = "┌"
                    elif px == ox2 and py == oy:
                        char = "┐"
                    elif px == ox and py == oy2:
                        char = "└"
                    elif px == ox2 and py == oy2:
                        char = "┘"
                    elif px == ox or px == ox2:
                        char = "│"
                    elif py == oy or py == oy2:
                        char = "─"
                    else:
                        # Inside inner area
                        char = fill_char

                    # 2. Check if this cell is a face (Highest priority within a placement)
                    for fr in pl.face_rects_page:
                        if fr.contains_point(px, py):
                            char = "☺"
                            break

                    grid[cy][cx] = char

        # Redraw page margins on top of everything
        for py in range(H):
            for px in range(W):
                is_in_live = pm <= px < (W - pm) and pm <= py < (H - pm)
                if not is_in_live:
                    cx, cy = to_canvas(px, py)
                    grid[cy][cx] = " "

        # Render the grid to terminal
        for row in grid:
            print("".join(row))


def render_pdf(pages: list[PageLayout], cfg: Config, out_pdf: Path) -> None:
    render_pages_gpu(pages, cfg, out_pdf=out_pdf)


# --------------------------- Layout serialization (optional) ---------------------------

JSONL_LAYOUT_VERSION = 1


def _layout_metadata(cfg: Config) -> dict[str, Any]:
    from photobook.rect import GRID_INCHES

    return {
        "grid_inches": GRID_INCHES,
        "page_w_in": cfg.page_w_in,
        "page_h_in": cfg.page_h_in,
        "page_w_grid": cfg.page_w_grid,
        "page_h_grid": cfg.page_h_grid,
        "dpi": cfg.dpi,
        "margin_in": cfg.margin_in,
        "margin_grid": cfg.margin_grid,
        "page_margin_in": cfg.page_margin_in,
        "page_margin_grid": cfg.page_margin_grid,
        "face_safe_in": cfg.face_safe_in,
        "overlap_max": cfg.overlap_max,
        "scale": cfg.scale,
    }


def _placement_to_json_obj(pl: Placement) -> dict[str, Any]:
    from photobook.rect import grid_to_inches

    def rect_grid(r: GridRect) -> dict[str, int]:
        return {
            "x": r.x,
            "y": r.y,
            "w": r.w,
            "h": r.h,
        }

    def rect_inches(r: GridRect) -> dict[str, float]:
        return {
            "x": grid_to_inches(r.x),
            "y": grid_to_inches(r.y),
            "w": grid_to_inches(r.w),
            "h": grid_to_inches(r.h),
        }

    return {
        "photo_id": pl.photo_id,
        "path": pl.path,
        "face_count": pl.face_count,
        "outer_grid": rect_grid(pl.outer),
        "inner_grid": rect_grid(pl.inner),
        "outer_in": rect_inches(pl.outer),
        "inner_in": rect_inches(pl.inner),
        "inner_px": {"w": pl.inner_w_px, "h": pl.inner_h_px},
        "faces_grid": [rect_grid(fr) for fr in pl.face_rects_page],
        "faces_in": [rect_inches(fr) for fr in pl.face_rects_page],
        "face_safe_grid": [rect_grid(fr) for fr in pl.face_safe_rects_page],
        "face_safe_in": [rect_inches(fr) for fr in pl.face_safe_rects_page],
        "inner_area": pl.inner_area,
        "occluded_area_est": pl.occluded_area_est,
        "crop": {
            "x": pl.crop_x,
            "y": pl.crop_y,
            "w": pl.crop_w,
            "h": pl.crop_h,
        },
    }


def pages_to_json(
    pages: list[PageLayout],
    cfg: Config,
    group_boundaries: Optional[list[int]] = None,
) -> dict[str, Any]:
    if group_boundaries is None:
        group_boundaries = []

    return {
        **_layout_metadata(cfg),
        "group_boundaries": group_boundaries,
        "pages": [
            {
                "placements": [_placement_to_json_obj(pl) for pl in pg.placements]
            }
            for pg in pages
        ],
    }


def _grid_rect_from_json(obj: dict[str, Any]) -> GridRect:
    return GridRect(int(obj["x"]), int(obj["y"]), int(obj["w"]), int(obj["h"]))


def _placement_from_json(obj: dict[str, Any]) -> Placement:
    crop = obj["crop"]
    inner_px = obj["inner_px"]
    return Placement(
        photo_id=int(obj["photo_id"]),
        path=str(obj["path"]),
        face_count=int(obj["face_count"]),
        outer=_grid_rect_from_json(obj["outer_grid"]),
        inner=_grid_rect_from_json(obj["inner_grid"]),
        face_rects_page=[_grid_rect_from_json(fr) for fr in obj["faces_grid"]],
        face_safe_rects_page=[_grid_rect_from_json(fr) for fr in obj["face_safe_grid"]],
        inner_area=int(obj["inner_area"]),
        occluded_area_est=int(obj["occluded_area_est"]),
        inner_w_px=int(inner_px["w"]),
        inner_h_px=int(inner_px["h"]),
        crop_x=int(crop["x"]),
        crop_y=int(crop["y"]),
        crop_w=int(crop["w"]),
        crop_h=int(crop["h"]),
    )


def pages_from_json(data: dict[str, Any]) -> list[PageLayout]:
    pages_data = data["pages"]
    pages: list[PageLayout] = []
    for page in pages_data:
        placements = [_placement_from_json(pl) for pl in page["placements"]]
        pages.append(PageLayout(placements=placements))
    return pages


def _resume_artifact_dir_from_args(
    resume_out_arg: Optional[str], out_dir: Path
) -> Path:
    if resume_out_arg is None:
        return out_dir
    return Path(resume_out_arg).expanduser()


def _build_photo_lookup_from_pages(pages: list[PageLayout], cfg: Config) -> dict[int, Photo]:
    """Rebuild a lightweight photo lookup from saved rough placements."""
    photo_lookup: dict[int, Photo] = {}
    dpi_scale = 300.0 / max(1, cfg.dpi)

    for page in pages:
        for pl in page.placements:
            if pl.photo_id in photo_lookup:
                continue

            inner_w_px = pl.inner_w_px if pl.inner_w_px > 0 else grid_to_pixels(pl.inner.w, cfg.dpi)
            inner_h_px = pl.inner_h_px if pl.inner_h_px > 0 else grid_to_pixels(pl.inner.h, cfg.dpi)

            face_rects_grid = []
            for fr in pl.face_rects_page:
                x = max(0, fr.x - pl.inner.x)
                y = max(0, fr.y - pl.inner.y)
                w = min(fr.w, pl.inner.w - x)
                h = min(fr.h, pl.inner.h - y)
                if w > 0 and h > 0:
                    face_rects_grid.append(GridRect(x, y, w, h))

            photo_lookup[pl.photo_id] = Photo(
                id=pl.photo_id,
                path=pl.path,
                capture_dt=dt.datetime(1970, 1, 1),
                day=dt.date(1970, 1, 1),
                w_px=max(1, int(round(inner_w_px * dpi_scale))),
                h_px=max(1, int(round(inner_h_px * dpi_scale))),
                face_count=pl.face_count,
                inner_w_px=inner_w_px,
                inner_h_px=inner_h_px,
                inner_w_grid=pl.inner.w,
                inner_h_grid=pl.inner.h,
                outer_w_grid=pl.outer.w,
                outer_h_grid=pl.outer.h,
                face_rects_grid=face_rects_grid,
                crop_x=pl.crop_x,
                crop_y=pl.crop_y,
                crop_w=pl.crop_w,
                crop_h=pl.crop_h,
            )

    return photo_lookup


def _apply_layout_metadata_to_config(cfg: Config, data: dict[str, Any]) -> None:
    if "page_w_in" in data:
        cfg.page_w_in = float(data["page_w_in"])
    if "page_h_in" in data:
        cfg.page_h_in = float(data["page_h_in"])
    if "dpi" in data:
        cfg.dpi = int(data["dpi"])
    if "margin_in" in data:
        cfg.margin_in = float(data["margin_in"])
    if "face_safe_in" in data:
        cfg.face_safe_in = float(data["face_safe_in"])
    if "overlap_max" in data:
        cfg.overlap_max = float(data["overlap_max"])
    if "scale" in data:
        cfg.scale = float(data["scale"])
    if "page_margin_in" in data:
        cfg.page_margin_in = float(data["page_margin_in"])
    elif "page_margin_grid" in data:
        cfg.page_margin_in = int(data["page_margin_grid"]) * cfg.grid_in


def _append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, sort_keys=True))
        fp.write("\n")


def _initialize_jsonl_artifact(
    path: Path,
    *,
    kind: str,
    cfg: Config,
    stage_page_time: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        header = {
            "type": "header",
            "version": JSONL_LAYOUT_VERSION,
            "kind": kind,
            **_layout_metadata(cfg),
        }
        if stage_page_time is not None:
            header["stage_page_time"] = stage_page_time
        fp.write(json.dumps(header, sort_keys=True))
        fp.write("\n")


def _append_jsonl_complete(path: Path, *, page_count: int) -> None:
    _append_jsonl_record(
        path,
        {
            "type": "complete",
            "page_count": page_count,
        },
    )


def append_plan_page_jsonl(path: Path, page: PageLayout, page_index: int) -> None:
    _append_jsonl_record(
        path,
        {
            "type": "page",
            "page_no": page_index + 1,
            "photo_ids": [pl.photo_id for pl in page.placements],
            "placements": [_placement_to_json_obj(pl) for pl in page.placements],
        },
    )


def append_final_page_jsonl(path: Path, page: PageLayout, page_index: int) -> None:
    _append_jsonl_record(
        path,
        {
            "type": "page",
            "page_no": page_index + 1,
            "placements": [_placement_to_json_obj(pl) for pl in page.placements],
        },
    )


def append_final_page_jsonl_for_page_no(
    path: Path, page: PageLayout, page_no: int
) -> None:
    _append_jsonl_record(
        path,
        {
            "type": "page",
            "page_no": page_no,
            "placements": [_placement_to_json_obj(pl) for pl in page.placements],
        },
    )


def append_rough_attempt_jsonl(path: Path, record: dict[str, Any]) -> None:
    _append_jsonl_record(path, record)


def _write_plan_jsonl_artifact(
    path: Path,
    pages: list[PageLayout],
    *,
    cfg: Config,
    stage_page_time: float | None,
    complete: bool,
) -> None:
    _initialize_jsonl_artifact(
        path,
        kind="plan",
        cfg=cfg,
        stage_page_time=stage_page_time,
    )
    for idx, page in enumerate(pages):
        append_plan_page_jsonl(path, page, idx)
    if complete:
        _append_jsonl_complete(path, page_count=len(pages))


def _write_final_jsonl_artifact(
    path: Path,
    pages: list[PageLayout],
    *,
    cfg: Config,
    stage_page_time: float | None,
    complete: bool,
) -> None:
    _initialize_jsonl_artifact(
        path,
        kind="final",
        cfg=cfg,
        stage_page_time=stage_page_time,
    )
    for idx, page in enumerate(pages):
        append_final_page_jsonl(path, page, idx)
    if complete:
        _append_jsonl_complete(path, page_count=len(pages))


def _write_final_page_records_artifact(
    path: Path,
    page_records: list[tuple[int, PageLayout]],
    *,
    cfg: Config,
    stage_page_time: float | None,
    complete: bool,
) -> None:
    _initialize_jsonl_artifact(
        path,
        kind="final",
        cfg=cfg,
        stage_page_time=stage_page_time,
    )
    for page_no, page in page_records:
        append_final_page_jsonl_for_page_no(path, page, page_no)
    if complete:
        _append_jsonl_complete(path, page_count=len(page_records))


def _load_jsonl_artifact(path: Path, cfg: Config) -> _JsonlArtifactState:
    try:
        lines = path.read_text("utf-8").splitlines()
    except FileNotFoundError as e:
        raise ValueError(f"Resume placements file not found: {path}") from e

    if not lines:
        raise ValueError(f"Resume placements file is empty: {path}")

    try:
        records = [json.loads(line) for line in lines if line.strip()]
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in resume placements file: {path}: {e}") from e

    if not records:
        raise ValueError(f"Resume placements file is empty: {path}")

    header = records[0]
    if header.get("type") != "header":
        raise ValueError(f"Resume placements file missing header record: {path}")
    if int(header.get("version", 0)) != JSONL_LAYOUT_VERSION:
        raise ValueError(
            f"Unsupported resume placements version {header.get('version')} in {path}"
        )
    kind = header.get("kind")
    if kind not in {"rough", "plan", "final"}:
        raise ValueError(f"Unknown resume placements kind {kind!r}: {path}")

    _apply_layout_metadata_to_config(cfg, header)

    page_records: list[dict[str, Any]] = []
    complete_record: dict[str, Any] | None = None
    for record in records[1:]:
        rec_type = record.get("type")
        if rec_type == "page":
            page_records.append(record)
        elif rec_type == "complete":
            complete_record = record
        else:
            raise ValueError(f"Unknown record type {rec_type!r} in {path}")

    return _JsonlArtifactState(
        kind=str(kind),
        header=header,
        page_records=page_records,
        complete_record=complete_record,
    )


def load_plan_pages_from_jsonl(
    path: Path, cfg: Config
) -> tuple[list[PageLayout], bool, dict[str, Any]]:
    state = _load_jsonl_artifact(path, cfg)
    if state.kind != "plan":
        raise ValueError(f"Expected plan.jsonl artifact, got {state.kind}: {path}")

    pages: list[PageLayout] = []
    for idx, record in enumerate(state.page_records, start=1):
        page_no = int(record.get("page_no", idx))
        if page_no != idx:
            raise ValueError(f"Non-contiguous page numbering in {path}: expected {idx}, got {page_no}")
        placements = record.get("placements")
        if not isinstance(placements, list):
            raise ValueError(f"Invalid plan page record in {path}: {record}")
        page = PageLayout(placements=[_placement_from_json(pl) for pl in placements])
        photo_ids = [pl.photo_id for pl in page.placements]
        if not photo_ids:
            raise ValueError(f"Empty plan page in {path}: page_no={page_no}")
        stored_photo_ids = record.get("photo_ids")
        if stored_photo_ids is not None and list(stored_photo_ids) != photo_ids:
            raise ValueError(
                f"Plan page ids do not match placements in {path}: page_no={page_no}"
            )
        pages.append(page)

    return pages, state.complete_record is not None, state.header


def load_final_page_records_from_jsonl(
    path: Path, cfg: Config
) -> tuple[list[tuple[int, PageLayout]], bool, dict[str, Any]]:
    state = _load_jsonl_artifact(path, cfg)
    if state.kind != "final":
        raise ValueError(f"Expected final.jsonl artifact, got {state.kind}: {path}")

    page_records: list[tuple[int, PageLayout]] = []
    seen_page_nos: set[int] = set()
    for idx, record in enumerate(state.page_records, start=1):
        page_no = int(record.get("page_no", idx))
        if page_no < 1:
            raise ValueError(f"Invalid final page number in {path}: {page_no}")
        if page_no in seen_page_nos:
            raise ValueError(f"Duplicate final page number in {path}: {page_no}")
        seen_page_nos.add(page_no)
        placements = record.get("placements")
        if not isinstance(placements, list):
            raise ValueError(f"Invalid final page record in {path}: {record}")
        page_records.append(
            (
                page_no,
                PageLayout(placements=[_placement_from_json(pl) for pl in placements]),
            )
        )

    page_records.sort(key=lambda item: item[0])

    return page_records, state.complete_record is not None, state.header


def load_final_pages_from_jsonl(path: Path, cfg: Config) -> tuple[list[PageLayout], bool, dict[str, Any]]:
    page_records, complete, header = load_final_page_records_from_jsonl(path, cfg)
    pages = [page for _, page in page_records]

    return pages, complete, header


def _filter_resume_rough_final_page_records(
    page_records: list[tuple[int, PageLayout]],
    *,
    planned_before_resume_count: int,
) -> list[tuple[int, PageLayout]]:
    return [
        (page_no, page)
        for page_no, page in page_records
        if page_no > planned_before_resume_count
    ]


def write_heros_json(
    path: Path,
    *,
    hero_ids: list[int],
    regular_ids: list[int],
    cfg: Config,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": JSONL_LAYOUT_VERSION,
        **_layout_metadata(cfg),
        "hero_ids": list(hero_ids),
        "regular_ids": list(regular_ids),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), "utf-8")


def load_heros_json(path: Path, cfg: Config) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except FileNotFoundError as e:
        raise ValueError(f"Hero metadata file not found: {path}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in hero metadata file: {path}: {e}") from e

    if int(data.get("version", 0)) != JSONL_LAYOUT_VERSION:
        raise ValueError(f"Unsupported hero metadata version {data.get('version')} in {path}")
    _apply_layout_metadata_to_config(cfg, data)
    hero_ids = data.get("hero_ids")
    regular_ids = data.get("regular_ids")
    if not isinstance(hero_ids, list) or not all(isinstance(v, int) for v in hero_ids):
        raise ValueError(f"Invalid hero_ids in {path}")
    if not isinstance(regular_ids, list) or not all(isinstance(v, int) for v in regular_ids):
        raise ValueError(f"Invalid regular_ids in {path}")
    return data


def _validate_matching_layout_metadata(
    lhs: dict[str, Any],
    rhs: dict[str, Any],
    *,
    lhs_name: str,
    rhs_name: str,
) -> None:
    for key in (
        "page_w_in",
        "page_h_in",
        "dpi",
        "margin_in",
        "page_margin_in",
        "face_safe_in",
        "overlap_max",
        "scale",
    ):
        if lhs.get(key) != rhs.get(key):
            raise ValueError(
                f"Mismatched {key} between {lhs_name} and {rhs_name}: "
                f"{lhs.get(key)!r} != {rhs.get(key)!r}"
            )


def load_pages_from_json(path: Path, cfg: Config) -> list[PageLayout]:
    try:
        data = json.loads(path.read_text("utf-8"))
    except FileNotFoundError as e:
        raise ValueError(f"Resume placements file not found: {path}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in resume placements file: {path}: {e}") from e
    _apply_layout_metadata_to_config(cfg, data)
    try:
        return pages_from_json(data)
    except KeyError as e:
        raise ValueError(f"Resume placements file missing required key {e!s}: {path}") from e
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid placements payload in {path}: {e}") from e


def write_pages_json(path: Path, pages: list[PageLayout], cfg: Config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pages_to_json(pages, cfg), indent=2), "utf-8")


def append_rough_stats_jsonl(path: Path, records: list[dict[str, Any]]) -> int:
    if not records:
        return 0

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec))
            fp.write("\n")

    return len(records)


def _print_histogram(values: list[float], *, heading: str, label: str) -> None:
    if not values:
        return

    count = len(values)
    values_sorted = sorted(values)
    min_v = values_sorted[0]
    max_v = values_sorted[-1]
    mean_v = sum(values_sorted) / count

    def _quantile(p: float) -> float:
        idx = int((count - 1) * p)
        if idx < 0:
            return values_sorted[0]
        if idx >= count:
            return values_sorted[-1]
        return values_sorted[idx]

    p50 = _quantile(0.50)
    p95 = _quantile(0.95)
    print(
        (
            f"{heading} summary: samples={count} "
            f"min={min_v:.3f} max={max_v:.3f} mean={mean_v:.3f} "
            f"p50={p50:.3f} p95={p95:.3f}"
        ),
        file=sys.stderr,
    )

    bins = 10
    if max_v == min_v:
        print(f"{heading} histogram:", file=sys.stderr)
        print(
            f"{min_v:.3f}-{max_v:.3f}: {'#' * count} ({count})",
            file=sys.stderr,
        )
        return

    bucket = (max_v - min_v) / bins
    hist = [0] * bins
    for value in values:
        idx = int((value - min_v) / bucket)
        if idx >= bins:
            idx = bins - 1
        hist[idx] += 1

    max_count = max(hist)
    scale = 40 // max_count if max_count > 40 else 1
    if scale == 0:
        scale = 1
    print(f"{heading} histogram ({label}):", file=sys.stderr)
    for i, value in enumerate(hist):
        lo = min_v + (bucket * i)
        hi = lo + bucket if i + 1 < bins else max_v
        bar = "#" * (value // scale)
        print(
            f" {lo:.3f}-{hi:.3f}: {bar:<40} ({value})",
            file=sys.stderr,
        )


def _print_rough_time_histogram(durations: list[float]) -> None:
    _print_histogram(
        durations,
        heading="rough timing",
        label="seconds",
    )


def _print_rough_success_count_histogram(success_counts: list[int]) -> None:
    _print_histogram(
        [float(count) for count in success_counts],
        heading="rough success-count",
        label="successes/page",
    )


def _reflow_page_log_base(log_dir: Path, page_num: int) -> Path:
    return log_dir / f"{page_num:04d}"


def _reflow_layout_record(
    page: PageLayout,
    cfg: Config,
    *,
    page_num: int,
    stage: str,
    solver: str,
    pass_no: int | None = None,
    iteration: int | None = None,
    scale_ratio: float | None = None,
    target_count: int | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "type": "layout",
        "page_no": page_num,
        "stage": stage,
        "solver": solver,
        "coverage": calculate_page_coverage(page, cfg),
        "placements": [_placement_to_json_obj(pl) for pl in page.placements],
    }
    if pass_no is not None:
        record["pass_no"] = pass_no
    if iteration is not None:
        record["iteration"] = iteration
    if scale_ratio is not None:
        record["scale_ratio"] = scale_ratio
    if target_count is not None:
        record["target_count"] = target_count
    return record


def _write_reflow_page_logs(
    log_dir: Path,
    *,
    page_num: int,
    lines: list[str],
    layout_records: list[dict[str, Any]],
) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_base = _reflow_page_log_base(log_dir, page_num)
    log_base.with_suffix(".log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with log_base.with_suffix(".jsonl").open("w", encoding="utf-8") as fp:
        for record in layout_records:
            fp.write(json.dumps(record, sort_keys=True))
            fp.write("\n")


def _reconstruct_page_from_photo_ids(
    photo_ids: list[int],
    photo_map: dict[int, Photo],
    cfg: Config,
    *,
    rough_time: float,
    seed: int,
) -> PageLayout:
    page_photos: list[Photo] = []
    for photo_id in photo_ids:
        photo = photo_map.get(photo_id)
        if photo is None:
            raise ValueError(f"Resume page references unknown photo_id={photo_id}")
        page_photos.append(photo)

    if rough_time > 0.0:
        solve_cfg = replace(cfg, page_time=rough_time)
        solved = _solve_single_page_pool_fit_only(
            page_photos,
            solve_cfg,
            seed=seed,
            require_all=True,
        )
        if solved is None:
            raise RuntimeError(
                "Failed to reconstruct rough page from plan.jsonl "
                f"(photo_ids={photo_ids})"
            )
        return solved.page

    from photobook.lower_bound import solve_lower_bound_page

    lb_result = solve_lower_bound_page(page_photos, cfg)
    if [pl.photo_id for pl in lb_result.placements] != photo_ids:
        raise RuntimeError(
            "Lower-bound resume reconstruction diverged from plan.jsonl "
            f"(expected={photo_ids}, got={[pl.photo_id for pl in lb_result.placements]})"
        )
    return PageLayout(lb_result.placements)


def _reconstruct_pages_from_plan_records(
    plan_photo_ids: list[list[int]],
    photo_map: dict[int, Photo],
    cfg: Config,
    *,
    rough_time: float,
    seed: int,
) -> list[PageLayout]:
    pages: list[PageLayout] = []
    for idx, photo_ids in enumerate(plan_photo_ids):
        pages.append(
            _reconstruct_page_from_photo_ids(
                photo_ids,
                photo_map,
                cfg,
                rough_time=rough_time,
                seed=seed + idx,
            )
        )
    return pages


def _load_source_photos_for_layout(
    input_dir: Path,
    cfg: Config,
    *,
    threads: int,
    faces_backend: str,
    gpus: str | None,
    det_size: int,
    det_thresh: float,
    min_face_score: int,
    use_heros: bool,
) -> tuple[list[Photo], list[Photo], list[Photo]]:
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if min_face_score < 1 or min_face_score > 3:
        raise ValueError(f"--min-face-score must be between 1 and 3 (got {min_face_score})")

    paths = discover_images(input_dir)
    if not paths:
        raise ValueError("No supported images found.")

    cache_base = faces.default_cache_base(input_dir)
    cache_base.mkdir(parents=True, exist_ok=True)

    meta_cache_path = cache_base / "meta.json"
    cv_cache_path = faces.face_cache_path(cache_base)

    meta_cache, meta_mtime = load_cache(meta_cache_path)
    cv_cache, cv_mtime = load_cache(cv_cache_path)

    metas = Photo.read_photos(
        paths, max_workers=threads, cache=meta_cache, cache_mtime=meta_mtime
    )

    if faces_backend == "insightface":
        records = cv_cache.setdefault("records", {})
        with _tqdm(total=len(metas), desc="Faces: detect", unit="img") as pbar:
            faces.detect_faces(
                metas,
                records,
                cache_mtime=cv_mtime,
                gpus=gpus,
                det_size=det_size,
                det_thresh=det_thresh,
                progress=pbar,
            )
        save_cache(meta_cache_path, meta_cache)
        save_cache(cv_cache_path, cv_cache)
        det_size_valid = (det_size // 32) * 32
        score_cache = faces.ensure_flash_scores(
            metas,
            cache_base=cache_base,
            det_size=det_size_valid,
            det_thresh=det_thresh,
            threads=threads,
        )
        curated_count = faces.ensure_flash_curation(
            metas,
            score_cache,
            cache_base=cache_base,
            face_cache_path=cv_cache_path,
            det_size=det_size_valid,
            det_thresh=det_thresh,
            min_face_score=min_face_score,
        )
        assert curated_count == len(metas), (
            f"Flash curation expected for all photos, got {curated_count}/{len(metas)}"
        )
        print(
            f"Applied Flash curation to {curated_count} photos",
            file=sys.stderr,
        )
    else:
        from PIL import Image, ImageOps

        for m in tqdm(metas, desc="Sizes: read", unit="img"):
            with Image.open(m.path) as im0:
                m.w_px, m.h_px = ImageOps.exif_transpose(im0).size
            m.face_boxes_px = []

    save_cache(meta_cache_path, meta_cache)
    save_cache(cv_cache_path, cv_cache)

    for m in metas:
        try:
            m.populate_sizes(cfg)
        except Exception as exc:
            raise RuntimeError(f"populate_sizes failed for image: {m.path}") from exc

    metas = _sort_photos(metas)
    if not use_heros:
        return metas, [], metas

    hero_threshold_in = 8.0
    heroes: list[Photo] = []
    regular: list[Photo] = []
    for m in metas:
        short_px = min(m.w_px, m.h_px)
        if m.face_count >= 5 and short_px / cfg.dpi > hero_threshold_in:
            heroes.append(m)
        else:
            regular.append(m)

    if heroes:
        print(
            (
                f"Hero photos extracted from sorted photos: {len(heroes)} "
                "(queued for post-limit insertion)"
            ),
            file=sys.stderr,
        )

    return metas, heroes, regular if heroes else metas


# --------------------------- CLI ---------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate overlap-permissive photo collages into 11x14 pages at 300 DPI by default."
            " Output JPG (fast) and/or PDF (HQ)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input_dir", type=str, help="Directory containing source photos")
    p.add_argument(
        "--out",
        type=str,
        default="out_photobook",
        help="Output directory for checkpoints, pages, and optional JSON artifacts",
    )

    p.add_argument(
        "--format",
        type=str,
        choices=["jpg", "pdf", "both"],
        default="jpg",
        help="Primary output format. Use 'both' for JPG and PDF.",
    )
    p.add_argument(
        "--maxpage",
        "--pages",
        dest="maxpage",
        type=int,
        default=None,
        help="Stop after the first N completed pages. Must be >=1. Omit for all pages.",
    )
    p.add_argument(
        "--heros",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Insert dedicated hero pages for high-face photos after normal planning.",
    )
    p.add_argument(
        "--dpi", type=int, default=300, help="DPI for layout/rendering."
    )

    p.add_argument(
        "--overlap",
        type=float,
        default=25.0,
        help=(
            "Max overlap as fraction or percent (for backward-compatibility). "
            "Accepts 0.0-1.0 or 0-100."
        ),
    )
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Downscale multiplier for 3/4/5-inch short-side targets. Margin/padding remains fixed.",
    )
    p.add_argument(
        "--margin",
        type=float,
        default=0.0625,
        help="Render-only white border around each photo in inches (0.0 to 0.25).",
    )
    p.add_argument(
        "--page-margin",
        type=float,
        default=0.5,
        help="Blank page margin in inches. Must be a multiple of 0.25.",
    )

    p.add_argument(
        "--rough-time",
        type=float,
        default=12.0,
        help=(
            "Time budget in seconds for each CP-SAT page solve during rough planning. "
            "If both --rough-time and --final-time are 0, lower-bound heuristic-only mode is used."
        ),
    )
    p.add_argument(
        "--final-time",
        type=float,
        default=1.0,
        help=(
            "Time budget in seconds for each CP-SAT page solve during reflow/ refinement. "
            "Set to 0 to skip reflow."
        ),
    )
    p.add_argument(
        "--threads",
        type=int,
        default=min(32, (os.cpu_count() or 8) * 2),
        help="Thread pool size for photo metadata loading and EXIF parsing.",
    )

    p.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for deterministic tie-break behavior.",
    )

    p.add_argument(
        "--faces",
        type=str,
        choices=["insightface", "none"],
        default="insightface",
        help="Face detection backend: insightface or none to skip face detection entirely.",
    )
    p.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU ids for parallel uncached face-detection workers (e.g. 0,0,1,1,1,2).",
    )
    p.add_argument(
        "--det-size",
        type=int,
        default=1280,
        help="InsightFace det_size input resolution.",
    )
    p.add_argument(
        "--det-thresh",
        type=float,
        default=0.2,
        help="InsightFace det_thresh; lower values increase recall and may add false positives.",
    )
    p.add_argument(
        "--min-face-score",
        type=int,
        default=1,
        help="Only keep Flash-scored faces with classification >= this value for downstream layout.",
    )
    p.add_argument(
        "--debug-overlay",
        action="store_true",
        help="Enable face/safety-zone debug overlays during render output.",
    )
    p.add_argument(
        "--debug",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print ASCII page previews during planning.",
    )
    p.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable image rendering to JPG/PDF after planning.",
    )
    p.add_argument(
        "--layout-json",
        type=str,
        default=None,
        help="Write full layout/placement JSON to this path.",
    )
    p.add_argument(
        "--resume",
        type=str,
        choices=["rough", "final"],
        default=None,
        help=(
            "Resume from prior progress in --resume-out or --out. "
            "'rough' resumes/uses plan.jsonl, restarts final.jsonl, and only replays "
            "cached final pages planned during this rough run. "
            "'final' resumes final.jsonl by recomputing only missing cached pages."
        ),
    )
    p.add_argument(
        "--resume-out",
        type=str,
        default=None,
        help="Read resume artifacts from this out dir instead of --out.",
    )
    p.add_argument(
        "--print-requirements",
        action="store_true",
        help="Print dependency names (no versions) and exit.",
    )

    return p.parse_args(argv)


def _apply_page_limit(
    pages: list[PageLayout], max_pages: int | None
) -> list[PageLayout]:
    if max_pages is None:
        return pages

    if max_pages <= 0:
        return []

    return pages[:max_pages]


def _plan_regular_pages(
    photos: list[Photo],
    cfg: Config,
    seed: int,
    max_pages: int | None,
    rough_time: float,
    on_committed_page: Optional[Callable[[PageLayout, int], None]] = None,
    on_rough_attempt: Optional[Callable[[dict[str, Any]], None]] = None,
    page_index_offset: int = 0,
) -> list[PageLayout]:
    if rough_time > 0.0:
        return plan_pages_for_photos(
            photos,
            cfg,
            seed=seed,
            max_pages=max_pages,
            on_committed_page=on_committed_page,
            on_rough_attempt=on_rough_attempt,
            page_index_offset=page_index_offset,
        )

    from photobook.lower_bound import solve_pages_lower_bound

    return solve_pages_lower_bound(
        photos,
        cfg,
        max_pages=max_pages,
        on_committed_page=on_committed_page,
        page_index_offset=page_index_offset,
    )


def _render_requested_outputs(
    pages: list[PageLayout],
    cfg: Config,
    output_format: str,
    out_dir: Path,
) -> None:
    if not cfg.render:
        return

    if output_format in ("jpg", "both"):
        jpg_dir = out_dir / "quick_jpg"
        render_gpu_jpg_pages(pages, cfg, jpg_dir)

    if output_format in ("pdf", "both"):
        pdf_path = out_dir / "photobook.pdf"
        render_pdf(pages, cfg, pdf_path)


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    if args.print_requirements:
        reqs = [
            "Pillow",
            "exifread",
            "tqdm",
            "ortools",
        ]
        reqs.extend(
            [
                "# optional: faces",
                "insightface",
                "onnxruntime-gpu",
                "nvidia-cudnn-cu12",
                "cupy-cuda12x",
            ]
        )
        reqs.extend(
            [
                "# optional: render",
                "opencv-python",
                "pynvjpeg",
                "reportlab",
            ]
        )
        print("\n".join(reqs))
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlap = float(args.overlap)
    if overlap > 1.0:
        overlap = overlap / 100.0
    overlap = clamp(overlap, 0.0, 0.95)

    rough_time = float(args.rough_time)
    final_time = float(args.final_time)

    cfg = Config(
        dpi=int(args.dpi),
        overlap_max=overlap,
        scale=float(args.scale),
        margin_in=float(args.margin),
        page_margin_in=float(args.page_margin),
        page_time=rough_time,
    )

    # Validate grid alignment for dimensions and margins
    from photobook.rect import GRID_INCHES

    for name, val in [
        ("page-width", cfg.page_w_in),
        ("page-height", cfg.page_h_in),
        ("page-margin", cfg.page_margin_in),
    ]:
        if abs(val % GRID_INCHES) > 1e-5:
            print(
                f"Error: {name} ({val}) must be a multiple of {GRID_INCHES}",
                file=sys.stderr,
            )
            return 1
    if cfg.margin_in < 0.0 or cfg.margin_in > 0.25:
        print(
            f"Error: --margin must be between 0.0 and 0.25 inches (got {cfg.margin_in})",
            file=sys.stderr,
        )
        return 1

    cfg.debug_ascii = args.debug
    set_tqdm_enabled(not args.debug)
    import photobook.photo as photo
    photo.set_tqdm_enabled(not args.debug)
    cfg.debug_overlay = args.debug_overlay
    cfg.render = args.render
    cfg.checkpoint_dir = out_dir
    if args.maxpage is not None and args.maxpage < 1:
        print(f"Error: --maxpage must be >= 1 (got {args.maxpage})", file=sys.stderr)
        return 1
    resume_mode = args.resume
    resume_artifact_dir = _resume_artifact_dir_from_args(args.resume_out, out_dir)

    plan_path = out_dir / "plan.jsonl"
    final_path = out_dir / "final.jsonl"
    rough_stats_path = out_dir / "rough.jsonl"
    heros_path = out_dir / "heros.json"
    resume_heros_path = resume_artifact_dir / "heros.json"

    regular_pages: list[PageLayout] = []
    heroes: list[Photo] = []
    regular_metas_set: list[Photo] = []
    photo_map: dict[int, Photo] = {}
    rough_success_durations: list[float] = []
    rough_success_counts_by_page: dict[int, int] = {}

    resume_plan_pages: list[PageLayout] = []
    resume_plan_complete = False
    resume_plan_header: dict[str, Any] | None = None
    resume_plan_path: Path | None = None
    resume_plan_pages_before_rough = 0
    resume_final_page_records: list[tuple[int, PageLayout]] = []
    resume_final_complete = False
    resume_final_header: dict[str, Any] | None = None
    resume_final_path: Path | None = None
    if resume_mode == "rough":
        resume_plan_path = resume_artifact_dir / "plan.jsonl"
        try:
            resume_plan_pages, resume_plan_complete, resume_plan_header = (
                load_plan_pages_from_jsonl(resume_plan_path, cfg)
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        resume_plan_pages_before_rough = len(resume_plan_pages)
        resume_final_candidate = resume_artifact_dir / "final.jsonl"
        if resume_final_candidate.exists():
            try:
                (
                    resume_final_page_records,
                    resume_final_complete,
                    resume_final_header,
                ) = load_final_page_records_from_jsonl(resume_final_candidate, cfg)
            except ValueError:
                resume_final_page_records = []
                resume_final_complete = False
                resume_final_header = None
            else:
                resume_final_path = resume_final_candidate
        print(
            f"Resumed rough plan: {resume_plan_path} "
            f"(pages={len(resume_plan_pages)}, photos={sum(len(pg.placements) for pg in resume_plan_pages)})",
            file=sys.stderr,
        )
    elif resume_mode == "final":
        resume_final_candidate = resume_artifact_dir / "final.jsonl"
        if resume_final_candidate.exists():
            try:
                (
                    resume_final_page_records,
                    resume_final_complete,
                    resume_final_header,
                ) = load_final_page_records_from_jsonl(resume_final_candidate, cfg)
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1
            resume_final_path = resume_final_candidate
            print(
                f"Resumed final: {resume_final_candidate} "
                f"(pages={len(resume_final_page_records)}, photos={sum(len(pg.placements) for _, pg in resume_final_page_records)})",
                file=sys.stderr,
            )
            if not resume_final_complete:
                resume_plan_path = resume_artifact_dir / "plan.jsonl"
                try:
                    resume_plan_pages, resume_plan_complete, resume_plan_header = (
                        load_plan_pages_from_jsonl(resume_plan_path, cfg)
                    )
                except ValueError as e:
                    print(f"Error: {e}", file=sys.stderr)
                    return 1
                if not resume_plan_complete:
                    print(
                        "Error: --resume final requires a complete plan.jsonl",
                        file=sys.stderr,
                    )
                    return 1
                assert resume_plan_header is not None
                assert resume_final_header is not None
                try:
                    _validate_matching_layout_metadata(
                        resume_plan_header,
                        resume_final_header,
                        lhs_name=str(resume_plan_path),
                        rhs_name=str(resume_final_path),
                    )
                except ValueError as e:
                    print(f"Error: {e}", file=sys.stderr)
                    return 1
        else:
            resume_plan_path = resume_artifact_dir / "plan.jsonl"
            try:
                resume_plan_pages, resume_plan_complete, resume_plan_header = (
                    load_plan_pages_from_jsonl(resume_plan_path, cfg)
                )
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1
            if not resume_plan_complete:
                print(
                    "Error: --resume final requires a complete plan.jsonl",
                    file=sys.stderr,
                )
                return 1
            print(
                f"Resumed final from rough plan: {resume_plan_path} "
                f"(pages={len(resume_plan_pages)}, photos={sum(len(pg.placements) for pg in resume_plan_pages)})",
                file=sys.stderr,
            )

    need_source_photos = (
        resume_mode is None
        or resume_plan_path is not None
        or not resume_final_complete
        or resume_heros_path.exists()
    )
    use_heros = (
        args.heros if resume_mode is None else (args.heros or resume_heros_path.exists())
    )

    if need_source_photos:
        try:
            _all_metas, heroes, regular_metas_set = _load_source_photos_for_layout(
                Path(args.input_dir),
                cfg,
                threads=int(args.threads),
                faces_backend=args.faces,
                gpus=args.gpus,
                det_size=int(args.det_size),
                det_thresh=float(args.det_thresh),
                min_face_score=int(args.min_face_score),
                use_heros=use_heros,
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2 if "Input directory does not exist" in str(e) or "--min-face-score" in str(e) else 1
        except RuntimeError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

        photo_map = {m.id: m for m in regular_metas_set}

        if resume_mode is None and args.heros:
            write_heros_json(
                heros_path,
                hero_ids=[p.id for p in heroes],
                regular_ids=[p.id for p in regular_metas_set],
                cfg=cfg,
            )
        elif resume_heros_path.exists():
            try:
                heros_meta = load_heros_json(resume_heros_path, cfg)
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1
            assert isinstance(heros_meta, dict)
            try:
                _validate_matching_layout_metadata(
                    heros_meta,
                    _layout_metadata(cfg),
                    lhs_name=str(resume_heros_path),
                    rhs_name="current-config",
                )
            except ValueError as e:
                print(f"Error: {e}", file=sys.stderr)
                return 1
            if heros_meta["hero_ids"] != [p.id for p in heroes]:
                print(
                    (
                        f"Error: hero metadata does not match current source scan: {resume_heros_path} "
                        f"(expected {heros_meta['hero_ids']}, got {[p.id for p in heroes]})"
                    ),
                    file=sys.stderr,
                )
                return 1
            if heros_meta["regular_ids"] != [p.id for p in regular_metas_set]:
                print(
                    (
                        f"Error: regular photo ids in hero metadata do not match current source scan: {resume_heros_path}"
                    ),
                    file=sys.stderr,
                )
                return 1
            if heros_path != resume_heros_path:
                write_heros_json(
                    heros_path,
                    hero_ids=[p.id for p in heroes],
                    regular_ids=[p.id for p in regular_metas_set],
                    cfg=cfg,
                )
        elif use_heros:
            write_heros_json(
                heros_path,
                hero_ids=[p.id for p in heroes],
                regular_ids=[p.id for p in regular_metas_set],
                cfg=cfg,
            )

    def _on_rough_attempt(record: dict[str, Any]) -> None:
        append_rough_attempt_jsonl(rough_stats_path, record)
        if record.get("result") != "success":
            return
        duration = record.get("duration_s")
        if isinstance(duration, (int, float)):
            rough_success_durations.append(float(duration))
        page_no = record.get("page_no")
        if isinstance(page_no, int):
            rough_success_counts_by_page[page_no] = (
                rough_success_counts_by_page.get(page_no, 0) + 1
            )

    if resume_mode is None:
        if rough_time > 0.0:
            _initialize_jsonl_artifact(
                rough_stats_path,
                kind="rough",
                cfg=cfg,
                stage_page_time=rough_time,
            )
        _initialize_jsonl_artifact(
            plan_path,
            kind="plan",
            cfg=cfg,
            stage_page_time=rough_time,
        )
        regular_pages = _plan_regular_pages(
            regular_metas_set,
            cfg,
            seed=int(args.seed),
            max_pages=args.maxpage,
            rough_time=rough_time,
            on_committed_page=lambda page, idx: append_plan_page_jsonl(
                plan_path, page, idx
            ),
            on_rough_attempt=_on_rough_attempt if rough_time > 0.0 else None,
        )
        _append_jsonl_complete(plan_path, page_count=len(regular_pages))
    else:
        if resume_mode == "rough":
            assert resume_plan_path is not None
            selected_ids = {
                pl.photo_id
                for page in resume_plan_pages
                for pl in page.placements
            }
            needs_rough_replan = not resume_plan_complete
            if resume_plan_path != plan_path or needs_rough_replan:
                _write_plan_jsonl_artifact(
                    plan_path,
                    resume_plan_pages,
                    cfg=cfg,
                    stage_page_time=(resume_plan_header or {}).get("stage_page_time"),
                    complete=resume_plan_complete and not needs_rough_replan,
                )
            if needs_rough_replan:
                if rough_time > 0.0 and not rough_stats_path.exists():
                    _initialize_jsonl_artifact(
                        rough_stats_path,
                        kind="rough",
                        cfg=cfg,
                        stage_page_time=rough_time,
                    )
                remaining_regular = [
                    photo for photo in regular_metas_set if photo.id not in selected_ids
                ]
                new_pages = _plan_regular_pages(
                    remaining_regular,
                    cfg,
                    seed=int(args.seed),
                    max_pages=None
                    if args.maxpage is None
                    else max(0, args.maxpage - len(resume_plan_pages)),
                    rough_time=rough_time,
                    on_committed_page=lambda page, idx: append_plan_page_jsonl(
                        plan_path, page, idx
                    ),
                    on_rough_attempt=_on_rough_attempt if rough_time > 0.0 else None,
                    page_index_offset=len(resume_plan_pages),
                )
                resume_plan_pages.extend(new_pages)
                _append_jsonl_complete(plan_path, page_count=len(resume_plan_pages))
                resume_plan_complete = True

            regular_pages = list(resume_plan_pages)
            if resume_final_page_records:
                resume_final_page_records = _filter_resume_rough_final_page_records(
                    resume_final_page_records,
                    planned_before_resume_count=resume_plan_pages_before_rough,
                )
        elif resume_plan_path is not None:
            if resume_plan_path != plan_path:
                _write_plan_jsonl_artifact(
                    plan_path,
                    resume_plan_pages,
                    cfg=cfg,
                    stage_page_time=(resume_plan_header or {}).get("stage_page_time"),
                    complete=resume_plan_complete,
                )
            regular_pages = list(resume_plan_pages)
        elif resume_final_complete:
            regular_pages = [page for _, page in resume_final_page_records]
        else:
            print(
                "Error: incomplete final.jsonl requires a matching plan.jsonl",
                file=sys.stderr,
            )
            return 1

    if resume_plan_path is not None and resume_final_page_records:
        if any(page_no > len(resume_plan_pages) for page_no, _ in resume_final_page_records):
            print(
                "Error: final.jsonl has more pages than plan.jsonl",
                file=sys.stderr,
            )
            return 1
        for page_no, page in resume_final_page_records:
            expected_ids = [pl.photo_id for pl in resume_plan_pages[page_no - 1].placements]
            actual_ids = [pl.photo_id for pl in page.placements]
            if actual_ids != expected_ids:
                print(
                    (
                        f"Error: final/page entry does not match plan at page {page_no}: "
                        f"expected {expected_ids}, got {actual_ids}"
                    ),
                    file=sys.stderr,
                )
                return 1

    if not regular_pages and not (use_heros and heroes):
        print("No pages produced.", file=sys.stderr)
        return 1

    regular_pages = _apply_page_limit(regular_pages, args.maxpage)
    if resume_final_page_records and args.maxpage is not None:
        resume_final_page_records = [
            (page_no, page)
            for page_no, page in resume_final_page_records
            if page_no <= args.maxpage
        ]

    final_stage_time = final_time
    if resume_final_page_records and final_stage_time <= 0.0:
        final_stage_time = float((resume_final_header or {}).get("stage_page_time", 1.0))

    saved_final_page_records = list(resume_final_page_records)
    saved_final_page_map = {page_no: page for page_no, page in saved_final_page_records}
    remaining_page_numbers = [
        page_no
        for page_no in range(1, len(regular_pages) + 1)
        if page_no not in saved_final_page_map
    ]
    remaining_pages = [regular_pages[page_no - 1] for page_no in remaining_page_numbers]
    if resume_mode == "final" and saved_final_page_records:
        cached_page_nos = [page_no for page_no, _ in saved_final_page_records]
        if remaining_page_numbers:
            print(
                (
                    "Resume final: "
                    f"recomputing {len(remaining_page_numbers)} pages; "
                    f"cached=[{_format_page_number_spans(cached_page_nos)}], "
                    f"missing=[{_format_page_number_spans(remaining_page_numbers)}]"
                ),
                file=sys.stderr,
            )
        else:
            print(
                (
                    "Resume final cache: "
                    f"using all {len(saved_final_page_records)} cached pages; "
                    f"cached=[{_format_page_number_spans(cached_page_nos)}]; "
                    "nothing to recompute"
                ),
                file=sys.stderr,
            )
    if not remaining_pages:
        if (
            resume_final_path is None
            or resume_final_path != final_path
            or resume_final_page_records != saved_final_page_records
            or not resume_final_complete
        ):
            _write_final_page_records_artifact(
                final_path,
                saved_final_page_records,
                cfg=cfg,
                stage_page_time=final_stage_time,
                complete=len(saved_final_page_records) == len(regular_pages),
            )
        regular_pages = [saved_final_page_map[page_no] for page_no in range(1, len(regular_pages) + 1)]
    else:
        if (
            resume_final_path is None
            or resume_final_path != final_path
            or resume_final_page_records != saved_final_page_records
            or resume_final_complete
        ):
            _write_final_page_records_artifact(
                final_path,
                saved_final_page_records,
                cfg=cfg,
                stage_page_time=final_stage_time,
                complete=False,
            )
            final_target_path = final_path
        else:
            final_target_path = resume_final_path

        if final_stage_time > 0.0 and remaining_pages:
            new_final_pages = reflow_pages_with_page_time(
                remaining_pages,
                photo_map,
                cfg,
                on_committed_page=lambda page, idx: append_final_page_jsonl(
                    final_target_path,
                    page,
                    idx,
                ),
                page_time=final_stage_time,
                rough_time=rough_time,
                log_dir=out_dir / "log",
                page_numbers=remaining_page_numbers,
            )
        else:
            new_final_pages = remaining_pages
            for page_no, page in zip(remaining_page_numbers, new_final_pages):
                append_final_page_jsonl_for_page_no(final_target_path, page, page_no)

        for page_no, page in zip(remaining_page_numbers, new_final_pages):
            saved_final_page_map[page_no] = page
        regular_pages = [
            saved_final_page_map[page_no]
            for page_no in range(1, len(regular_pages) + 1)
        ]
        _append_jsonl_complete(final_target_path, page_count=len(regular_pages))

    pages = list(_apply_page_limit(regular_pages, args.maxpage))

    if use_heros and heroes:
        all_photo_map = {p.id: p for p in regular_metas_set + heroes}
        hero_pages = [(h, create_hero_page(h, cfg)) for h in heroes]
        hero_pages.sort(key=lambda hp: hp[0].capture_dt, reverse=True)

        for hero_photo, hero_page in hero_pages:
            pos = find_optimal_insertion(hero_photo, pages, all_photo_map)
            pages.insert(pos, hero_page)

        print(
            f"Inserted {len(heroes)} hero pages at optimal positions",
            file=sys.stderr,
        )

    all_placements = [pl for pg in pages for pl in pg.placements]
    total_photos = len(all_placements)
    print(
        f"Layout summary: Pages={len(pages)}, Photos={len(all_placements)}/{total_photos}",
        file=sys.stderr,
    )

    # Optional layout JSON
    if args.layout_json:
        payload = pages_to_json(pages, cfg)
        Path(args.layout_json).write_text(json.dumps(payload, indent=2), "utf-8")

    # Render
    if cfg.debug_ascii:
        render_ascii_debug(pages, cfg)

    if rough_time > 0.0 and rough_success_durations:
        print(f"Wrote rough solve stats: {rough_stats_path}", file=sys.stderr)
        _print_rough_time_histogram(rough_success_durations)
        _print_rough_success_count_histogram(
            list(rough_success_counts_by_page.values())
        )

    _render_requested_outputs(pages, cfg, args.format, out_dir)

    print(f"{len(all_placements)} photos, {len(pages)} pages. Output: {out_dir.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
