#!/usr/bin/env python3
"""photobook_collage.py

Command-line tool to lay out photos onto 11x14 inch pages (300 DPI) in an
overlapping collage style, avoiding face occlusion.

Grid Unit System
----------------
All layout calculations use a discrete grid system where:
- 1 grid unit = 0.25 inches (GRID_INCHES constant in rect.py)
- Page dimensions: 14" x 11" = 56 x 44 grid units
- Photo margin: 0.25" = 1 grid unit on each side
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
- Border (white margin) around each photo: 0.25 inch (1 grid unit, constant).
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
  - Layout planning is incremental per page, expanding an active pool by day chunks.
  - For each page, single-page optimization balances coverage and edge/contact alignment.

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
import concurrent.futures
import math
from dataclasses import dataclass, field, replace
import datetime as dt
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
from typing import Any, Optional

from tqdm import tqdm as _tqdm

from photobook.photo import Photo
from photobook.rect import (
    GridRect,
    Rect,
    grid_to_pixels,
    inches_to_grid,
    inches_to_grid_ceil,
)


def tqdm(*args, **kwargs):
    kwargs["disable"] = True
    return _tqdm(*args, **kwargs)


# --------------------------- Geometry helpers ---------------------------


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _ensure_cuda_library_path() -> None:
    candidate_lib_dirs = [
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cudnn"
        / "lib",
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cublas"
        / "lib",
    ]
    existing_dirs = [str(p) for p in candidate_lib_dirs if p.is_dir()]
    if not existing_dirs:
        return

    existing = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if os.environ.get("LD_LIBRARY_PATH") else []
    merged = [*existing_dirs, *existing]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(merged))


def _face_providers(gpu_id: int) -> list[Any]:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        print(
            "CUDAExecutionProvider is not available in this onnxruntime build; "
            "falling back to CPUExecutionProvider for face detection.",
            file=sys.stderr,
        )
        return ["CPUExecutionProvider"]

    return [("CUDAExecutionProvider", {"device_id": gpu_id}), "CPUExecutionProvider"]


def _parse_gpu_cdl(gpus: str) -> list[int]:
    gpu_ids = [int(tok.strip()) for tok in gpus.split(",") if tok.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU id")
    return gpu_ids


def _face_cache_key(path: str) -> str:
    return str(Path(path).resolve())


def _detect_faces_worker(
    jobs: list[tuple[int, str]], gpu_id: int, det_size_valid: int, det_thresh: float
) -> list[tuple[int, int, int, list[tuple[float, float, float, float]]]]:
    import io
    import logging
    from contextlib import redirect_stderr, redirect_stdout

    import cupy as cp
    import numpy as np
    import nvjpeg
    from PIL import Image, ImageOps

    _ensure_cuda_library_path()
    logging.getLogger("insightface").setLevel(logging.ERROR)
    logging.getLogger("onnxruntime").setLevel(logging.ERROR)

    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(providers=_face_providers(gpu_id))

    app.prepare(
        ctx_id=gpu_id,
        det_thresh=det_thresh,
        det_size=(det_size_valid, det_size_valid),
    )
    nj = nvjpeg.NvJpeg()

    out: list[tuple[int, int, int, list[tuple[float, float, float, float]]]] = []
    for idx, path in jobs:
        p = Path(path)
        raw_bytes = p.read_bytes()
        img_gpu = nj.decode(raw_bytes)
        img_np = cp.asnumpy(img_gpu)
        im = Image.fromarray(img_np)
        im = ImageOps.exif_transpose(im).convert("RGB")
        w_px, h_px = im.size
        assert w_px > 0 and h_px > 0
        img_bgr = np.array(im)[:, :, ::-1]

        faces = app.get(img_bgr)
        bbs: list[tuple[float, float, float, float]] = []
        for f in faces:
            bb = getattr(f, "bbox", None)
            if bb is None:
                continue
            x1, y1, x2, y2 = map(float, bb)
            bbs.append((min(w_px, x1), min(h_px, y1), min(w_px, x2), min(h_px, y2)))
        out.append((idx, w_px, h_px, bbs))
    return out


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
    """Return covered grid cells in live area under the single area definition."""

    live_rect = GridRect(
        cfg.page_margin_grid,
        cfg.page_margin_grid,
        cfg.page_w_grid - 2 * cfg.page_margin_grid,
        cfg.page_h_grid - 2 * cfg.page_margin_grid,
    )

    inner_cells: set[tuple[int, int]] = set()
    for pl in page.placements:
        inner = pl.inner.intersection(live_rect)
        if inner is not None:
            inner_cells.update(_iter_rect_cells(inner))

    margin_by_photo: dict[int, set[tuple[int, int]]] = {}
    for pl in page.placements:
        outer = pl.outer.intersection(live_rect)
        if outer is None:
            continue

        inner = pl.inner.intersection(live_rect)
        margin_cells = _iter_rect_cells(outer)
        if inner is not None:
            margin_cells.difference_update(_iter_rect_cells(inner))
        margin_by_photo[pl.photo_id] = margin_cells

    margin_owner: dict[tuple[int, int], int] = {}
    for photo_id, cells in margin_by_photo.items():
        for cell in cells:
            margin_owner[cell] = photo_id

    visible_margin: set[tuple[int, int]] = set()
    for photo_id, margin_cells in margin_by_photo.items():
        for x, y in margin_cells:
            if (
                x == live_rect.x
                or x == live_rect.x2 - 1
                or y == live_rect.y
                or y == live_rect.y2 - 1
            ):
                continue

            touches_inner = any(
                (x + dx, y + dy) in inner_cells
                for dx, dy in (
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                )
            )
            if not touches_inner:
                continue

            touches_other_margin = any(
                margin_owner.get((x + dx, y + dy), photo_id) != photo_id
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            if touches_other_margin:
                continue

            visible_margin.add((x, y))

    covered_cells = set(inner_cells)
    covered_cells.update(visible_margin)
    return covered_cells


def natural_sort_key(s: str) -> list[Any]:
    """Key for natural sorting (e.g., '2' before '10')."""
    return [
        int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)
    ]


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

    # Photo border (white margin around each photo)
    margin_in: float = 0.25

    # Blank page margin (kept clear; photos may extend under it and be cropped)
    page_margin_in: float = 0.5

    # Placement space extends beyond the physical page by this amount on each side.
    # With a 0.25" grid, 1.0" adds 4 grid cells of off-page space on each edge.
    off_page_margin_in: float = 1.0

    face_safe_in: float = 0.5
    bleed_in: float = 0.5
    overlap_max: float = 0.40
    scale: float = 1.0
    page_time: float = 1.0

    # debug overlays
    debug_ascii: bool = False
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
        """Photo margin in grid units (0.25" = 1 grid unit)."""
        return inches_to_grid(self.margin_in)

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
    cache_path.write_text(json.dumps(data, indent=2, sort_keys=True), "utf-8")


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
    inner = GridRect(
        x + cfg.margin_grid,
        y + cfg.margin_grid,
        photo.inner_w_grid,
        photo.inner_h_grid,
    )

    def fail(msg: str):
        return (None, msg) if return_reason else None

    # Must intersect the live area at least a bit (page margin stays blank)
    if outer.intersection_area(live) <= 0:
        return fail(f"Outer {outer} does not intersect live area {live}")

    # Cropping by the page margin/frame counts against overlap_max.
    # If no faces, we are more conservative about what can be covered.
    overlap_allowed = cfg.overlap_max
    if photo.face_count == 0:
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
        if outer.intersects(pl.inner):
            for i_f, fr_page in enumerate(pl.face_rects_page):
                if outer.intersects(fr_page):
                    return fail(
                        f"Outer {outer} occludes face {i_f} of existing photo {pl.path}"
                    )

        # Check against safety expansion zones of existing photos.
        for i_f, rs in enumerate(pl.face_safe_rects_page):
            if outer.intersects(rs):
                return fail(
                    f"Outer {outer} violates safety zone of face {i_f} of photo {pl.path}"
                )

    # Constraint 2: Occlusion by other photos
    # Overlap limit: new outer may cover existing inner, but not too much.
    for pl in page.placements:
        if pl.photo_id == ignore_photo_id:
            continue
        add_cov = outer.intersection_area(pl.inner)
        overlap_allowed_existing = cfg.overlap_max * (
            0.2 if pl.face_count == 0 else 1.0
        )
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
        add_cov = placement.outer.intersection_area(pl.inner)
        pl.occluded_area_est += add_cov

    page.placements.append(placement)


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
        m = self.cfg.margin_grid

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
            inner_x0 = x[i] + m
            inner_y0 = y[i] + m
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
        v_areas = []  # Index i -> visible area used for solver objective (outer ∩ live_rect)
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
            # 1. Live area intersection (outer must touch the live rect)
            live_x1, live_y1 = self.lm, self.lm
            live_x2, live_y2 = self.page_w - self.lm, self.page_h - self.lm

            # Intersection check: outer.x < live.x2 AND outer.x2 > live.x1 ...
            model.Add(x[i] < live_x2)
            model.Add(x[i] + p1.outer_w_grid > live_x1)
            model.Add(y[i] < live_y2)
            model.Add(y[i] + p1.outer_h_grid > live_y1)

            # 2. Visibility / Occlusion setup
            inner_w = p1.inner_w_grid
            inner_h = p1.inner_h_grid
            inner_area = inner_w * inner_h
            outer_w = p1.outer_w_grid
            outer_h = p1.outer_h_grid
            outer_area = outer_w * outer_h

            # Inner rect start positions
            ix_start = x[i] + cfg.margin_grid
            iy_start = y[i] + cfg.margin_grid
            ix_end = ix_start + inner_w
            iy_end = iy_start + inner_h

            # Bounds for live_rect: [lm, page_w - lm]
            l_min_x, l_max_x = self.lm, self.page_w - self.lm
            l_min_y, l_max_y = self.lm, self.page_h - self.lm

            # Intersection variables with live_rect
            v_x_start = model.NewIntVar(l_min_x, l_max_x, f"vx_s_{i}")
            v_x_end = model.NewIntVar(l_min_x, l_max_x, f"vx_e_{i}")
            v_y_start = model.NewIntVar(l_min_y, l_max_y, f"vy_s_{i}")
            v_y_end = model.NewIntVar(l_min_y, l_max_y, f"vy_e_{i}")

            model.AddMaxEquality(v_x_start, [l_min_x, ix_start])
            model.AddMinEquality(v_x_end, [l_max_x, ix_start + inner_w])
            model.AddMaxEquality(v_y_start, [l_min_y, iy_start])
            model.AddMinEquality(v_y_end, [l_max_y, iy_start + inner_h])

            v_w = model.NewIntVar(0, inner_w, f"vw_{i}")
            v_h = model.NewIntVar(0, inner_h, f"vh_{i}")
            model.Add(v_w == v_x_end - v_x_start)
            model.Add(v_h == v_y_end - v_y_start)

            v_area = model.NewIntVar(0, inner_area, f"va_{i}")
            model.AddMultiplicationEquality(v_area, [v_w, v_h])

            # Coverage objective: visible outer rect (including photo margin) in live area.
            o_v_x_start = model.NewIntVar(l_min_x, l_max_x, f"ovx_s_{i}")
            o_v_x_end = model.NewIntVar(l_min_x, l_max_x, f"ovx_e_{i}")
            o_v_y_start = model.NewIntVar(l_min_y, l_max_y, f"ovy_s_{i}")
            o_v_y_end = model.NewIntVar(l_min_y, l_max_y, f"ovy_e_{i}")

            model.AddMaxEquality(o_v_x_start, [l_min_x, x[i]])
            model.AddMinEquality(o_v_x_end, [l_max_x, x[i] + outer_w])
            model.AddMaxEquality(o_v_y_start, [l_min_y, y[i]])
            model.AddMinEquality(o_v_y_end, [l_max_y, y[i] + outer_h])

            o_v_w = model.NewIntVar(0, outer_w, f"ovw_{i}")
            o_v_h = model.NewIntVar(0, outer_h, f"ovh_{i}")
            model.Add(o_v_w == o_v_x_end - o_v_x_start)
            model.Add(o_v_h == o_v_y_end - o_v_y_start)

            o_v_area = model.NewIntVar(0, outer_area, f"ova_{i}")
            model.AddMultiplicationEquality(o_v_area, [o_v_w, o_v_h])
            v_areas.append(o_v_area)

            # Invisible due to cropping (area - visible_area)
            area_outside = model.NewIntVar(0, inner_area, f"out_area_{i}")
            model.Add(area_outside == inner_area - v_area)
            areas_outside.append(area_outside)

            # 3. Face safe zones must be within physical page bounds [0, page_w/h]
            for fr in p1.face_rects_grid:
                # face_safe_grid is the expansion amount
                # Absolute pos: ix_start + fr.x - safe, etc.
                safe = cfg.face_safe_grid
                model.Add(ix_start + fr.x - safe >= 0)
                model.Add(ix_start + fr.x + fr.w + safe <= self.page_w)
                model.Add(iy_start + fr.y - safe >= 0)
                model.Add(iy_start + fr.y + fr.h + safe <= self.page_h)

            for j, p2 in enumerate(self.photos):
                if i == j:
                    continue

                same_page = model.NewBoolVar(f"same_{i}_{j}")
                model.Add(photo_page[i] == photo_page[j]).OnlyEnforceIf(same_page)
                model.Add(photo_page[i] != photo_page[j]).OnlyEnforceIf(same_page.Not())

                # 3. Face-safe zones & Z-order occlusion
                # If i > j, i is on top of j.
                if i > j:
                    # 3b. Measure adjacency between i inner edges and j outer edges.
                    jx_start = x[j]
                    jy_start = y[j]
                    jx_end = jx_start + p2.outer_w_grid
                    jy_end = jy_start + p2.outer_h_grid
                    y_overlap_span = max(p1.inner_h_grid, p2.outer_h_grid)
                    x_overlap_span = max(p1.inner_w_grid, p2.outer_w_grid)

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
                        # i.outer must not overlap j.inner + safe_r
                        b_left = model.NewBoolVar(f"fbl_{i}_{j}")
                        model.Add(
                            x[i] + p1.outer_w_grid <= x[j] + cfg.margin_grid + safe_r.x
                        ).OnlyEnforceIf([same_page, b_left])
                        b_right = model.NewBoolVar(f"fbr_{i}_{j}")
                        model.Add(
                            x[i] >= x[j] + cfg.margin_grid + safe_r.x2
                        ).OnlyEnforceIf([same_page, b_right])
                        b_top = model.NewBoolVar(f"fbt_{i}_{j}")
                        model.Add(
                            y[i] + p1.outer_h_grid <= y[j] + cfg.margin_grid + safe_r.y
                        ).OnlyEnforceIf([same_page, b_top])
                        b_bottom = model.NewBoolVar(f"fbb_{i}_{j}")
                        model.Add(
                            y[i] >= y[j] + cfg.margin_grid + safe_r.y2
                        ).OnlyEnforceIf([same_page, b_bottom])
                        model.AddBoolOr(
                            [b_left, b_right, b_top, b_bottom]
                        ).OnlyEnforceIf(same_page)

                    # 4. Z-order overlap limits: area(i.outer intersect j.inner) <= limit
                    # Calculate intersection of i.outer and j.inner
                    ix2_start = x[j] + cfg.margin_grid
                    iy2_start = y[j] + cfg.margin_grid

                    ij_x_start = model.NewIntVar(
                        -self.m, self.page_w + self.m, f"ijx_s_{i}_{j}"
                    )
                    ij_x_end = model.NewIntVar(
                        -self.m, self.page_w + self.m, f"ijx_e_{i}_{j}"
                    )
                    ij_y_start = model.NewIntVar(
                        -self.m, self.page_h + self.m, f"ijy_s_{i}_{j}"
                    )
                    ij_y_end = model.NewIntVar(
                        -self.m, self.page_h + self.m, f"ijy_e_{i}_{j}"
                    )

                    model.AddMaxEquality(ij_x_start, [x[i], ix2_start])
                    model.AddMinEquality(
                        ij_x_end, [x[i] + p1.outer_w_grid, ix2_start + p2.inner_w_grid]
                    )
                    model.AddMaxEquality(ij_y_start, [y[i], iy2_start])
                    model.AddMinEquality(
                        ij_y_end, [y[i] + p1.outer_h_grid, iy2_start + p2.inner_h_grid]
                    )

                    ij_w = model.NewIntVar(0, p2.inner_w_grid, f"ijw_{i}_{j}")
                    ij_h = model.NewIntVar(0, p2.inner_h_grid, f"ijh_{i}_{j}")

                    # Logic: if start >= end, width is 0.
                    model.Add(ij_w == 0).OnlyEnforceIf(same_page.Not())
                    model.Add(ij_h == 0).OnlyEnforceIf(same_page.Not())

                    model.AddMaxEquality(
                        ij_w, [0, ij_x_end - ij_x_start]
                    ).OnlyEnforceIf(same_page)
                    model.AddMaxEquality(
                        ij_h, [0, ij_y_end - ij_y_start]
                    ).OnlyEnforceIf(same_page)

                    ij_area = model.NewIntVar(
                        0, p2.inner_w_grid * p2.inner_h_grid, f"ija_{i}_{j}"
                    )
                    model.AddMultiplicationEquality(ij_area, [ij_w, ij_h])
                    ij_areas[(i, j)] = ij_area
                    # Note: ij_w/ij_h are already 0 if same_page is false.

        # 4. Independent Visibility and Occlusion limits for each photo j
        for j, p2 in enumerate(self.photos):
            inner_area_const = p2.inner_w_grid * p2.inner_h_grid
            overlap_allowed_factor = 0.2 if p2.face_count == 0 else 1.0
            overlap_limit = int(
                cfg.overlap_max * overlap_allowed_factor * inner_area_const
            )

            # Constraint 1: Visibility in live area (cropping by page boundaries)
            model.Add(areas_outside[j] <= overlap_limit)

            # Constraint 2: Occlusion by other photos (overlapping by higher-z photos)
            relevant_occlusions = [
                ij_areas[(i, j)] for i in range(j + 1, len(self.photos))
            ]
            if relevant_occlusions:
                total_occluded = model.NewIntVar(0, inner_area_const, f"total_occ_{j}")
                model.Add(total_occluded == sum(relevant_occlusions))
                model.Add(total_occluded <= overlap_limit)

        max_possible_area = sum(p.outer_w_grid * p.outer_h_grid for p in self.photos)
        max_occlusion_area = max_possible_area * max(1, len(self.photos) - 1)
        total_ij_occlusion = model.NewIntVar(0, max_occlusion_area, "total_ij_occlusion")
        if ij_areas:
            model.Add(total_ij_occlusion == sum(ij_areas.values()))
        else:
            model.Add(total_ij_occlusion == 0)

        if single_page:
            # Exact union of outer rectangles in live area for single-page optimization.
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

                            model.Add(x[i] <= cell_x).OnlyEnforceIf(in_x_start)
                            model.Add(x[i] > cell_x).OnlyEnforceIf(in_x_start.Not())
                            model.Add(x[i] + p.outer_w_grid > cell_x).OnlyEnforceIf(in_x_end)
                            model.Add(x[i] + p.outer_w_grid <= cell_x).OnlyEnforceIf(
                                in_x_end.Not()
                            )

                            model.Add(y[i] <= cell_y).OnlyEnforceIf(in_y_start)
                            model.Add(y[i] > cell_y).OnlyEnforceIf(in_y_start.Not())
                            model.Add(y[i] + p.outer_h_grid > cell_y).OnlyEnforceIf(in_y_end)
                            model.Add(y[i] + p.outer_h_grid <= cell_y).OnlyEnforceIf(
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

    Attempts to crop to page aspect ratio (14:11) centered on faces if possible,
    otherwise falls back to original aspect ratio centered on page.
    """
    from photobook.rect import inches_to_grid_ceil

    page_aspect = cfg.page_w_in / cfg.page_h_in  # 14/11 ≈ 1.273
    live_w_in = cfg.page_w_in - 2 * cfg.margin_in  # 13.5"
    live_h_in = cfg.page_h_in - 2 * cfg.margin_in  # 10.5"

    # Start with original photo dimensions in inches
    orig_w_in = photo.w_px / cfg.dpi
    orig_h_in = photo.h_px / cfg.dpi

    # Default: no crop (use full image)
    crop_x, crop_y, crop_w, crop_h = 0, 0, 0, 0
    final_w_in, final_h_in = orig_w_in, orig_h_in

    # Try to crop to page aspect ratio, centered on faces
    if photo.face_boxes_px:
        # Compute bounding box of all faces in original pixels
        face_min_x = min(fb[0] for fb in photo.face_boxes_px)
        face_min_y = min(fb[1] for fb in photo.face_boxes_px)
        face_max_x = max(fb[2] for fb in photo.face_boxes_px)
        face_max_y = max(fb[3] for fb in photo.face_boxes_px)
        face_cx = (face_min_x + face_max_x) / 2
        face_cy = (face_min_y + face_max_y) / 2
        face_bbox_w = face_max_x - face_min_x
        face_bbox_h = face_max_y - face_min_y

        # Determine crop dimensions that match page aspect ratio
        orig_aspect = photo.w_px / photo.h_px
        if orig_aspect > page_aspect:
            # Photo is wider than page aspect, crop width
            target_crop_h = photo.h_px
            target_crop_w = int(target_crop_h * page_aspect)
        else:
            # Photo is taller than page aspect, crop height
            target_crop_w = photo.w_px
            target_crop_h = int(target_crop_w / page_aspect)

        # Check if face bounding box fits within the crop
        # Add some padding around faces (20% of face bbox size)
        face_pad_x = face_bbox_w * 0.2
        face_pad_y = face_bbox_h * 0.2
        required_w = face_bbox_w + 2 * face_pad_x
        required_h = face_bbox_h + 2 * face_pad_y

        if target_crop_w >= required_w and target_crop_h >= required_h:
            # Faces fit within the crop, center crop on face center
            crop_w = target_crop_w
            crop_h = target_crop_h

            # Center the crop on faces, then clamp to image bounds
            crop_x = int(face_cx - crop_w / 2)
            crop_y = int(face_cy - crop_h / 2)

            # Clamp to image bounds
            crop_x = max(0, min(crop_x, photo.w_px - crop_w))
            crop_y = max(0, min(crop_y, photo.h_px - crop_h))

            final_w_in = crop_w / cfg.dpi
            final_h_in = crop_h / cfg.dpi
        # else: faces don't fit in cropped area, use original dimensions

    # Scale to fit within live area
    scale = min(live_w_in / final_w_in, live_h_in / final_h_in, 1.0)
    inner_w_in = final_w_in * scale
    inner_h_in = final_h_in * scale

    # Convert to pixels and grid
    inner_w_px = int(round(inner_w_in * cfg.dpi))
    inner_h_px = int(round(inner_h_in * cfg.dpi))
    inner_w_grid = inches_to_grid_ceil(inner_w_in)
    inner_h_grid = inches_to_grid_ceil(inner_h_in)
    outer_w_grid = inner_w_grid + 2 * cfg.margin_grid
    outer_h_grid = inner_h_grid + 2 * cfg.margin_grid

    # Center on page
    outer_x = (cfg.page_w_grid - outer_w_grid) // 2
    outer_y = (cfg.page_h_grid - outer_h_grid) // 2
    inner_x = outer_x + cfg.margin_grid
    inner_y = outer_y + cfg.margin_grid

    outer = GridRect(outer_x, outer_y, outer_w_grid, outer_h_grid)
    inner = GridRect(inner_x, inner_y, inner_w_grid, inner_h_grid)

    # Compute face rects in page coordinates (accounting for crop and scale)
    face_rects_page: list[GridRect] = []
    face_safe_rects_page: list[GridRect] = []

    if crop_w > 0:
        # Cropped: faces need to be translated relative to crop origin, then scaled
        for fb in photo.face_boxes_px:
            # Face in crop coordinates
            fx1 = fb[0] - crop_x
            fy1 = fb[1] - crop_y
            fx2 = fb[2] - crop_x
            fy2 = fb[3] - crop_y

            # Skip faces outside crop region
            if fx2 < 0 or fy2 < 0 or fx1 > crop_w or fy1 > crop_h:
                continue

            # Clamp to crop bounds
            fx1 = max(0, fx1)
            fy1 = max(0, fy1)
            fx2 = min(crop_w, fx2)
            fy2 = min(crop_h, fy2)

            # Scale to rendered size
            s = inner_w_px / crop_w  # scale factor from crop to rendered
            fx1_scaled = fx1 * s
            fy1_scaled = fy1 * s
            fw_scaled = (fx2 - fx1) * s
            fh_scaled = (fy2 - fy1) * s

            # Convert to inches then grid
            fx_in = fx1_scaled / cfg.dpi
            fy_in = fy1_scaled / cfg.dpi
            fw_in = fw_scaled / cfg.dpi
            fh_in = fh_scaled / cfg.dpi

            if fw_in > 0.001 and fh_in > 0.001:
                from photobook.rect import GRID_INCHES

                gx = int(fx_in / GRID_INCHES) + inner_x
                gy = int(fy_in / GRID_INCHES) + inner_y
                gw = inches_to_grid_ceil(fw_in)
                gh = inches_to_grid_ceil(fh_in)
                if gw >= 1 and gh >= 1:
                    fr = GridRect(gx, gy, gw, gh)
                    face_rects_page.append(fr)
                    face_safe_rects_page.append(fr.expanded(cfg.face_safe_grid))
    else:
        # No crop: use original face positions, scaled
        s = inner_w_px / photo.w_px
        for fb in photo.face_boxes_px:
            fx1_scaled = fb[0] * s
            fy1_scaled = fb[1] * s
            fw_scaled = (fb[2] - fb[0]) * s
            fh_scaled = (fb[3] - fb[1]) * s

            fx_in = fx1_scaled / cfg.dpi
            fy_in = fy1_scaled / cfg.dpi
            fw_in = fw_scaled / cfg.dpi
            fh_in = fh_scaled / cfg.dpi

            if fw_in > 0.001 and fh_in > 0.001:
                from photobook.rect import GRID_INCHES

                gx = int(fx_in / GRID_INCHES) + inner_x
                gy = int(fy_in / GRID_INCHES) + inner_y
                gw = inches_to_grid_ceil(fw_in)
                gh = inches_to_grid_ceil(fh_in)
                if gw >= 1 and gh >= 1:
                    fr = GridRect(gx, gy, gw, gh)
                    face_rects_page.append(fr)
                    face_safe_rects_page.append(fr.expanded(cfg.face_safe_grid))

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
        inner_w_px=inner_w_px,
        inner_h_px=inner_h_px,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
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
    scaled.inner_w_px = max(1, int(round(photo.inner_w_px * scale_factor)))
    scaled.inner_h_px = max(1, int(round(photo.inner_h_px * scale_factor)))

    inner_w_in = scaled.inner_w_px / cfg.dpi
    inner_h_in = scaled.inner_h_px / cfg.dpi

    # Keep within page-safe bounds (same as populate_sizes).
    max_inner_w = cfg.page_w_in + 2 * cfg.bleed_in - 2 * cfg.margin_in
    max_inner_h = cfg.page_h_in + 2 * cfg.bleed_in - 2 * cfg.margin_in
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
        scaled.inner_w_px = int(round(inner_w_in * cfg.dpi))
        scaled.inner_h_px = int(round(inner_h_in * cfg.dpi))

    face_rects_in_temp = scaled._faces_for_inner_px(
        scaled.inner_w_px, scaled.inner_h_px, cfg.dpi
    )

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
            scaled.inner_w_px = int(round(scaled.inner_w_px * scale_face))
            scaled.inner_h_px = int(round(scaled.inner_h_px * scale_face))
            face_rects_in_temp = scaled._faces_for_inner_px(
                scaled.inner_w_px, scaled.inner_h_px, cfg.dpi
            )

    target_scale = min(
        scaled.inner_w_px / float(photo.inner_w_px),
        scaled.inner_h_px / float(photo.inner_h_px),
    )
    if target_scale > 1.0:
        snapped_scale = _quantize_scale_to_grid_units(photo, cfg, target_scale)
        if snapped_scale < target_scale:
            scaled.inner_w_px = max(1, int(round(photo.inner_w_px * snapped_scale)))
            scaled.inner_h_px = int(round(photo.inner_h_px * snapped_scale))
            if scaled.inner_h_px <= 0:
                scaled.inner_h_px = 1
            face_rects_in_temp = scaled._faces_for_inner_px(
                scaled.inner_w_px, scaled.inner_h_px, cfg.dpi
            )

    scaled.inner_w_grid = inches_to_grid_ceil(scaled.inner_w_px / cfg.dpi)
    scaled.inner_h_grid = inches_to_grid_ceil(scaled.inner_h_px / cfg.dpi)
    scaled.outer_w_grid = scaled.inner_w_grid + 2 * cfg.margin_grid
    scaled.outer_h_grid = scaled.inner_h_grid + 2 * cfg.margin_grid
    scaled.face_rects_grid = scaled._faces_to_grid(face_rects_in_temp)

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
            if capped_count >= total_count:
                print(
                    f"Page {page_no}: Reflow request {max_scale_requested:.3f} "
                    "did not grow any photo (all capped to <=1.000 by DPI/page constraints)"
                )
            else:
                print(
                    f"Page {page_no}: Reflow request {max_scale_requested:.3f} "
                    f"grew {scaled_count}/{total_count} photos"
                )
        else:
            print(
                f"Page {page_no}: Reflow request {max_scale_requested:.3f} "
                f"grew {scaled_count}/{total_count} photos"
            )
        if dpi_limited:
            print(f"Page {page_no}: DPI-limited photos: " + ", ".join(dpi_limited))
        else:
            print(f"Page {page_no}: No photos were capped by DPI limit")

    return embiggened, did_change


def _solve_single_page_with_budget(photos: list[Photo], cfg: Config) -> list[PageLayout]:
    try:
        placer = CPSatPlacer(photos, cfg, max_pages=1)
        return placer.solve()
    except RuntimeError:
        return []


def reflow_pages_with_page_time(
    pages: list[PageLayout],
    photo_lookup: dict[int, Photo],
    cfg: Config,
    reflow_terminal: bool,
) -> list[PageLayout]:
    """Run a second pass to re-solve each page individually with page_time budget."""
    if not pages or cfg.page_time <= 0:
        return pages

    target_pages = pages if reflow_terminal else pages[:-1]
    refined: list[PageLayout] = []
    for page_num, page in enumerate(target_pages, start=1):
        if not page.placements:
            refined.append(page)
            continue

        page_photos = []
        for pl in page.placements:
            photo = photo_lookup.get(pl.photo_id)
            if photo is None:
                break
            page_photos.append(photo)

        if len(page_photos) != len(page.placements):
            refined.append(page)
            continue

        incoming_cover = calculate_page_coverage(page, cfg)
        first_pass = _solve_single_page_with_budget(page_photos, cfg)
        if not first_pass:
            refined.append(page)
            continue

        first_layout = first_pass[0]
        first_cover = calculate_page_coverage(first_layout, cfg)

        if cfg.debug_ascii:
            uncovered_ratio = clamp(1.0 - first_cover, 0.0, 1.0)
            live_area = (cfg.page_w_in - 2 * cfg.page_margin_in) * (
                cfg.page_h_in - 2 * cfg.page_margin_in
            )
            uncovered_sq = uncovered_ratio * live_area
            inc_uncovered_sq = (1.0 - incoming_cover) * live_area
            print(
                f"Reflow page {page_num}: "
                f"iter0_incoming_coverage={incoming_cover:.3f}, "
                f"iter1_local_solve={first_cover:.3f} "
                f"(Δ{first_cover - incoming_cover:+.3f} / {live_area * (first_cover - incoming_cover):.2f} sq in), "
                f"iter1_uncovered={uncovered_ratio:.3f} ({uncovered_sq:.2f}/{live_area:.2f} sq in), "
                f"iter0_uncovered={1.0 - incoming_cover:.3f} ({inc_uncovered_sq:.2f}/{live_area:.2f} sq in)"
            )

        if first_cover >= 1.0:
            refined.append(first_layout)
            continue

        reverse_scale = _reflow_scale_factor(first_cover, cfg.overlap_max)
        fixed_cover_for_reflow = first_cover
        if cfg.debug_ascii:
            print(
                f"Page {page_num}: reflow_iter loop start: "
                f"fixed reverse_scale={reverse_scale:.3f}, "
                f"start_coverage={first_cover:.3f}"
            )

        best_cover = first_cover
        best_layout = first_layout
        best_photos = page_photos
        iteration = 0

        while True:
            iteration += 1
            if cfg.debug_ascii:
                print(
                    f"Page {page_num}: iter {iteration}: incoming_coverage={best_cover:.3f}"
                )

            second_photos, did_scale = _embiggen_photos_to_reverse(
                best_photos,
                cfg,
                fixed_cover_for_reflow,
                debug=cfg.debug_ascii,
                page_no=page_num,
                reverse_scale=reverse_scale,
            )
            if not did_scale:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping (no effective reverse scale)"
                    )
                break

            second_pass = _solve_single_page_with_budget(second_photos, cfg)
            if not second_pass:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping (SAT solve failed)"
                    )
                break

            second_layout = second_pass[0]
            second_cover = calculate_page_coverage(second_layout, cfg)
            if cfg.debug_ascii:
                second_delta = second_cover - best_cover
                print(
                    f"Page {page_num}: iter {iteration}: solve={second_cover:.3f} "
                    f"(Δ{second_delta:+.3f} / {second_delta * live_area:+.2f} sq in)"
                )

            if second_cover <= best_cover:
                if cfg.debug_ascii:
                    print(
                        f"Page {page_num}: iter {iteration}: stopping (no improvement)"
                    )
                break

            best_cover = second_cover
            best_layout = second_layout
            best_photos = second_photos

        refined.append(best_layout)

    if not reflow_terminal and pages:
        refined.append(pages[-1])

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


def _build_incremental_day_chunks(
    photos: list[Photo], max_add_per_step: int = 10
) -> list[list[Photo]]:
    if max_add_per_step <= 0:
        raise ValueError("max_add_per_step must be > 0")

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
            chunks.append(day_photos[k : k + max_add_per_step])
            k += max_add_per_step
        i = j

    return chunks


def _estimated_pool_area_for_target(photos: list[Photo], live_area: int) -> int:
    if live_area <= 0:
        return 0
    return sum(min(live_area, p.outer_w_grid * p.outer_h_grid) for p in photos)


def _flatten_photo_chunks(chunks: list[list[Photo]]) -> list[Photo]:
    return [photo for chunk in chunks for photo in chunk]


def _day_blocks_from_active_chunks(active_chunks: list[list[Photo]]) -> list[list[Photo]]:
    day_blocks: list[list[Photo]] = []
    for chunk in active_chunks:
        if not chunk:
            continue
        chunk_day = _photo_day(chunk[0])
        if day_blocks and _photo_day(day_blocks[-1][0]) == chunk_day:
            day_blocks[-1].extend(chunk)
        else:
            day_blocks.append(list(chunk))
    return day_blocks


def _prefix_chunks_for_area(chunks: list[list[Photo]], target_area: int, live_area: int) -> int:
    if not chunks:
        return 0
    if target_area <= 0:
        return 1

    cumulative = 0
    for idx, chunk in enumerate(chunks, start=1):
        cumulative += _estimated_pool_area_for_target(chunk, live_area)
        if cumulative >= target_area:
            return idx
    return len(chunks)


def _probe_prefix_fit(
    chunks: list[list[Photo]],
    prefix_count: int,
    cfg: Config,
    seed: int,
    force_selected_ids: Optional[set[int]],
) -> bool:
    if prefix_count <= 0:
        return True
    if prefix_count > len(chunks):
        raise ValueError("prefix_count exceeds chunk count")

    probe_cfg = replace(cfg, page_time=max(0.01, cfg.page_time * 0.1))
    pool = _flatten_photo_chunks(chunks[:prefix_count])
    solved = _solve_single_page_pool(
        pool,
        probe_cfg,
        seed=seed,
        require_all=True,
        force_selected_ids=force_selected_ids,
    )
    return solved is not None


def _debug_pool_progress(cfg: Config, message: str) -> None:
    if cfg.debug_ascii:
        print(f"[plan] {message}", file=sys.stderr)


def _photo_checkpoint_record(photo: Photo) -> dict[str, Any]:
    return {
        "photo_id": photo.id,
        "path": photo.path,
        "capture_dt": photo.capture_dt.isoformat(),
        "day": photo.day.isoformat(),
        "face_count": photo.face_count,
        "outer_w_grid": photo.outer_w_grid,
        "outer_h_grid": photo.outer_h_grid,
        "inner_w_grid": photo.inner_w_grid,
        "inner_h_grid": photo.inner_h_grid,
        "w_px": photo.w_px,
        "h_px": photo.h_px,
    }


def _write_incremental_pool_checkpoint(
    cfg: Config,
    *,
    reason: str,
    seed: int,
    solve_idx: int,
    chunk_idx: int,
    chunks: list[list[Photo]],
    active_pool: list[Photo],
    pages: list[PageLayout],
    pinned_remaining: set[int],
) -> Path | None:
    if cfg.checkpoint_dir is None:
        return None

    checkpoint_dir = Path(cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    checkpoint_path = (
        checkpoint_dir / f"incremental_pool_checkpoint_{ts}_solve{solve_idx:04d}.json"
    )

    payload = {
        "reason": reason,
        "seed": seed,
        "solve_idx": solve_idx,
        "chunk_idx": chunk_idx,
        "chunks_total": len(chunks),
        "pages_completed": len(pages),
        "placed_photo_ids": [pl.photo_id for pg in pages for pl in pg.placements],
        "pinned_remaining": sorted(pinned_remaining),
        "active_pool_count": len(active_pool),
        "active_pool": [_photo_checkpoint_record(p) for p in active_pool],
        "remaining_chunk_sizes": [len(chunk) for chunk in chunks[chunk_idx:]],
        "remaining_chunk_photo_ids": [
            [photo.id for photo in chunk] for chunk in chunks[chunk_idx:]
        ],
    }
    checkpoint_path.write_text(json.dumps(payload, indent=2), "utf-8")
    return checkpoint_path


def _solve_single_page_pool(
    photos: list[Photo],
    cfg: Config,
    *,
    seed: int,
    require_all: bool = False,
    force_selected_ids: Optional[set[int]] = None,
    required_photo_ids: Optional[set[int]] = None,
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

    def _axis_overlap_len(
        start_a: Any,
        end_a: Any,
        start_b: Any,
        end_b: Any,
        span_limit: int,
        name: str,
    ) -> Any:
        coord_min = -m - span_limit
        coord_max = max(page_w, page_h) + m + span_limit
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

    def _build_selected_edge_score(model: Any, x: list[Any], y: list[Any], use: list[Any]) -> Any:
        def _overlap_length(start: Any, end: Any, span_limit: int, name: str) -> Any:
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
        mg = cfg.margin_grid
        for i, p in enumerate(photos):
            inner_x0 = x[i] + mg
            inner_y0 = y[i] + mg
            inner_x1 = inner_x0 + p.inner_w_grid
            inner_y1 = inner_y0 + p.inner_h_grid

            left_starts_before = model.NewBoolVar(f"edge_left_start_{i}")
            left_ends_after = model.NewBoolVar(f"edge_left_end_{i}")
            touches_left = model.NewBoolVar(f"edge_left_{i}")
            model.Add(inner_x0 <= 0).OnlyEnforceIf(left_starts_before)
            model.Add(inner_x0 >= 1).OnlyEnforceIf(left_starts_before.Not())
            model.Add(inner_x1 >= 1).OnlyEnforceIf(left_ends_after)
            model.Add(inner_x1 <= 0).OnlyEnforceIf(left_ends_after.Not())
            _equiv_and(touches_left, [left_starts_before, left_ends_after])
            left_len = _overlap_length(inner_y0, inner_y1, page_h, f"left_{i}")
            left_active = model.NewBoolVar(f"edge_left_active_{i}")
            _equiv_and(left_active, [touches_left, use[i]])
            edge_left = model.NewIntVar(0, page_h, f"edge_left_len_{i}")
            model.Add(edge_left == left_len).OnlyEnforceIf(left_active)
            model.Add(edge_left == 0).OnlyEnforceIf(left_active.Not())
            edge_lengths.append(edge_left)

            right_starts_before = model.NewBoolVar(f"edge_right_start_{i}")
            right_ends_after = model.NewBoolVar(f"edge_right_end_{i}")
            touches_right = model.NewBoolVar(f"edge_right_{i}")
            model.Add(inner_x0 <= page_w - 1).OnlyEnforceIf(right_starts_before)
            model.Add(inner_x0 >= page_w).OnlyEnforceIf(right_starts_before.Not())
            model.Add(inner_x1 >= page_w).OnlyEnforceIf(right_ends_after)
            model.Add(inner_x1 <= page_w - 1).OnlyEnforceIf(right_ends_after.Not())
            _equiv_and(touches_right, [right_starts_before, right_ends_after])
            right_len = _overlap_length(inner_y0, inner_y1, page_h, f"right_{i}")
            right_active = model.NewBoolVar(f"edge_right_active_{i}")
            _equiv_and(right_active, [touches_right, use[i]])
            edge_right = model.NewIntVar(0, page_h, f"edge_right_len_{i}")
            model.Add(edge_right == right_len).OnlyEnforceIf(right_active)
            model.Add(edge_right == 0).OnlyEnforceIf(right_active.Not())
            edge_lengths.append(edge_right)

            top_starts_before = model.NewBoolVar(f"edge_top_start_{i}")
            top_ends_after = model.NewBoolVar(f"edge_top_end_{i}")
            touches_top = model.NewBoolVar(f"edge_top_{i}")
            model.Add(inner_y0 <= 0).OnlyEnforceIf(top_starts_before)
            model.Add(inner_y0 >= 1).OnlyEnforceIf(top_starts_before.Not())
            model.Add(inner_y1 >= 1).OnlyEnforceIf(top_ends_after)
            model.Add(inner_y1 <= 0).OnlyEnforceIf(top_ends_after.Not())
            _equiv_and(touches_top, [top_starts_before, top_ends_after])
            top_len = _overlap_length(inner_x0, inner_x1, page_w, f"top_{i}")
            top_active = model.NewBoolVar(f"edge_top_active_{i}")
            _equiv_and(top_active, [touches_top, use[i]])
            edge_top = model.NewIntVar(0, page_w, f"edge_top_len_{i}")
            model.Add(edge_top == top_len).OnlyEnforceIf(top_active)
            model.Add(edge_top == 0).OnlyEnforceIf(top_active.Not())
            edge_lengths.append(edge_top)

            bottom_starts_before = model.NewBoolVar(f"edge_bottom_start_{i}")
            bottom_ends_after = model.NewBoolVar(f"edge_bottom_end_{i}")
            touches_bottom = model.NewBoolVar(f"edge_bottom_{i}")
            model.Add(inner_y0 <= page_h - 1).OnlyEnforceIf(bottom_starts_before)
            model.Add(inner_y0 >= page_h).OnlyEnforceIf(bottom_starts_before.Not())
            model.Add(inner_y1 >= page_h).OnlyEnforceIf(bottom_ends_after)
            model.Add(inner_y1 <= page_h - 1).OnlyEnforceIf(bottom_ends_after.Not())
            _equiv_and(touches_bottom, [bottom_starts_before, bottom_ends_after])
            bottom_len = _overlap_length(inner_x0, inner_x1, page_w, f"bottom_{i}")
            bottom_active = model.NewBoolVar(f"edge_bottom_active_{i}")
            _equiv_and(bottom_active, [touches_bottom, use[i]])
            edge_bottom = model.NewIntVar(0, page_w, f"edge_bottom_len_{i}")
            model.Add(edge_bottom == bottom_len).OnlyEnforceIf(bottom_active)
            model.Add(edge_bottom == 0).OnlyEnforceIf(bottom_active.Not())
            edge_lengths.append(edge_bottom)

        edge_score = model.NewIntVar(
            0,
            2 * (page_w + page_h) * max(1, len(photos)),
            "edge_perimeter_score_selected",
        )
        model.Add(edge_score == sum(edge_lengths))
        return edge_score

    ij_areas: dict[tuple[int, int], Any] = {}
    areas_outside: list[Any] = []
    photo_contact_lengths: list[Any] = []
    photo_contact_bounds: list[int] = []

    live_x1, live_y1 = lm, lm
    live_x2, live_y2 = page_w - lm, page_h - lm
    for i, p1 in enumerate(photos):
        model.Add(x[i] < live_x2).OnlyEnforceIf(use[i])
        model.Add(x[i] + p1.outer_w_grid > live_x1).OnlyEnforceIf(use[i])
        model.Add(y[i] < live_y2).OnlyEnforceIf(use[i])
        model.Add(y[i] + p1.outer_h_grid > live_y1).OnlyEnforceIf(use[i])

        inner_w = p1.inner_w_grid
        inner_h = p1.inner_h_grid
        inner_area = inner_w * inner_h
        ix_start = x[i] + cfg.margin_grid
        iy_start = y[i] + cfg.margin_grid
        ix_end = ix_start + inner_w
        iy_end = iy_start + inner_h

        v_x_start = model.NewIntVar(live_x1, live_x2, f"vx_s_{i}")
        v_x_end = model.NewIntVar(live_x1, live_x2, f"vx_e_{i}")
        v_y_start = model.NewIntVar(live_y1, live_y2, f"vy_s_{i}")
        v_y_end = model.NewIntVar(live_y1, live_y2, f"vy_e_{i}")
        model.AddMaxEquality(v_x_start, [live_x1, ix_start])
        model.AddMinEquality(v_x_end, [live_x2, ix_start + inner_w])
        model.AddMaxEquality(v_y_start, [live_y1, iy_start])
        model.AddMinEquality(v_y_end, [live_y2, iy_start + inner_h])

        v_w = model.NewIntVar(0, inner_w, f"vw_{i}")
        v_h = model.NewIntVar(0, inner_h, f"vh_{i}")
        model.Add(v_w == v_x_end - v_x_start)
        model.Add(v_h == v_y_end - v_y_start)

        v_area = model.NewIntVar(0, inner_area, f"va_{i}")
        model.AddMultiplicationEquality(v_area, [v_w, v_h])
        area_outside = model.NewIntVar(0, inner_area, f"out_area_{i}")
        model.Add(area_outside == inner_area - v_area)
        areas_outside.append(area_outside)

        for fr in p1.face_rects_grid:
            safe = cfg.face_safe_grid
            model.Add(ix_start + fr.x - safe >= 0).OnlyEnforceIf(use[i])
            model.Add(ix_start + fr.x + fr.w + safe <= page_w).OnlyEnforceIf(use[i])
            model.Add(iy_start + fr.y - safe >= 0).OnlyEnforceIf(use[i])
            model.Add(iy_start + fr.y + fr.h + safe <= page_h).OnlyEnforceIf(use[i])

        for j, p2 in enumerate(photos):
            if i <= j:
                continue

            both_used = model.NewBoolVar(f"both_used_{i}_{j}")
            _equiv_and(both_used, [use[i], use[j]])

            jx_start = x[j]
            jy_start = y[j]
            jx_end = jx_start + p2.outer_w_grid
            jy_end = jy_start + p2.outer_h_grid
            y_overlap_span = max(p1.inner_h_grid, p2.outer_h_grid)
            x_overlap_span = max(p1.inner_w_grid, p2.outer_w_grid)

            i_l_j_r = model.NewBoolVar(f"i_l_j_r_{i}_{j}")
            model.Add(ix_start == jx_end).OnlyEnforceIf(i_l_j_r)
            model.Add(ix_start != jx_end).OnlyEnforceIf(i_l_j_r.Not())
            i_l_j_r_active = model.NewBoolVar(f"i_l_j_r_active_{i}_{j}")
            _equiv_and(i_l_j_r_active, [i_l_j_r, both_used])
            overlap_l = _axis_overlap_len(
                iy_start, iy_end, jy_start, jy_end, y_overlap_span, f"i_l_j_r_{i}_{j}"
            )
            i_l_j_r_len = model.NewIntVar(0, y_overlap_span, f"i_l_j_r_len_{i}_{j}")
            model.Add(i_l_j_r_len == overlap_l).OnlyEnforceIf(i_l_j_r_active)
            model.Add(i_l_j_r_len == 0).OnlyEnforceIf(i_l_j_r_active.Not())

            i_r_j_l = model.NewBoolVar(f"i_r_j_l_{i}_{j}")
            model.Add(ix_end == jx_start).OnlyEnforceIf(i_r_j_l)
            model.Add(ix_end != jx_start).OnlyEnforceIf(i_r_j_l.Not())
            i_r_j_l_active = model.NewBoolVar(f"i_r_j_l_active_{i}_{j}")
            _equiv_and(i_r_j_l_active, [i_r_j_l, both_used])
            overlap_r = _axis_overlap_len(
                iy_start, iy_end, jy_start, jy_end, y_overlap_span, f"i_r_j_l_{i}_{j}"
            )
            i_r_j_l_len = model.NewIntVar(0, y_overlap_span, f"i_r_j_l_len_{i}_{j}")
            model.Add(i_r_j_l_len == overlap_r).OnlyEnforceIf(i_r_j_l_active)
            model.Add(i_r_j_l_len == 0).OnlyEnforceIf(i_r_j_l_active.Not())

            i_t_j_b = model.NewBoolVar(f"i_t_j_b_{i}_{j}")
            model.Add(iy_start == jy_end).OnlyEnforceIf(i_t_j_b)
            model.Add(iy_start != jy_end).OnlyEnforceIf(i_t_j_b.Not())
            i_t_j_b_active = model.NewBoolVar(f"i_t_j_b_active_{i}_{j}")
            _equiv_and(i_t_j_b_active, [i_t_j_b, both_used])
            overlap_t = _axis_overlap_len(
                ix_start, ix_end, jx_start, jx_end, x_overlap_span, f"i_t_j_b_{i}_{j}"
            )
            i_t_j_b_len = model.NewIntVar(0, x_overlap_span, f"i_t_j_b_len_{i}_{j}")
            model.Add(i_t_j_b_len == overlap_t).OnlyEnforceIf(i_t_j_b_active)
            model.Add(i_t_j_b_len == 0).OnlyEnforceIf(i_t_j_b_active.Not())

            i_b_j_t = model.NewBoolVar(f"i_b_j_t_{i}_{j}")
            model.Add(iy_end == jy_start).OnlyEnforceIf(i_b_j_t)
            model.Add(iy_end != jy_start).OnlyEnforceIf(i_b_j_t.Not())
            i_b_j_t_active = model.NewBoolVar(f"i_b_j_t_active_{i}_{j}")
            _equiv_and(i_b_j_t_active, [i_b_j_t, both_used])
            overlap_b = _axis_overlap_len(
                ix_start, ix_end, jx_start, jx_end, x_overlap_span, f"i_b_j_t_{i}_{j}"
            )
            i_b_j_t_len = model.NewIntVar(0, x_overlap_span, f"i_b_j_t_len_{i}_{j}")
            model.Add(i_b_j_t_len == overlap_b).OnlyEnforceIf(i_b_j_t_active)
            model.Add(i_b_j_t_len == 0).OnlyEnforceIf(i_b_j_t_active.Not())

            photo_contact_lengths.extend(
                [i_l_j_r_len, i_r_j_l_len, i_t_j_b_len, i_b_j_t_len]
            )
            photo_contact_bounds.extend(
                [y_overlap_span, y_overlap_span, x_overlap_span, x_overlap_span]
            )

            for fr in p2.face_rects_grid:
                safe_r = fr.expanded(cfg.face_safe_grid)
                b_left = model.NewBoolVar(f"fbl_{i}_{j}")
                model.Add(
                    x[i] + p1.outer_w_grid <= x[j] + cfg.margin_grid + safe_r.x
                ).OnlyEnforceIf([both_used, b_left])
                b_right = model.NewBoolVar(f"fbr_{i}_{j}")
                model.Add(x[i] >= x[j] + cfg.margin_grid + safe_r.x2).OnlyEnforceIf(
                    [both_used, b_right]
                )
                b_top = model.NewBoolVar(f"fbt_{i}_{j}")
                model.Add(
                    y[i] + p1.outer_h_grid <= y[j] + cfg.margin_grid + safe_r.y
                ).OnlyEnforceIf([both_used, b_top])
                b_bottom = model.NewBoolVar(f"fbb_{i}_{j}")
                model.Add(y[i] >= y[j] + cfg.margin_grid + safe_r.y2).OnlyEnforceIf(
                    [both_used, b_bottom]
                )
                model.AddBoolOr([b_left, b_right, b_top, b_bottom]).OnlyEnforceIf(
                    both_used
                )

            ix2_start = x[j] + cfg.margin_grid
            iy2_start = y[j] + cfg.margin_grid
            ij_x_start = model.NewIntVar(-m, page_w + m, f"ijx_s_{i}_{j}")
            ij_x_end = model.NewIntVar(-m, page_w + m, f"ijx_e_{i}_{j}")
            ij_y_start = model.NewIntVar(-m, page_h + m, f"ijy_s_{i}_{j}")
            ij_y_end = model.NewIntVar(-m, page_h + m, f"ijy_e_{i}_{j}")
            model.AddMaxEquality(ij_x_start, [x[i], ix2_start])
            model.AddMinEquality(
                ij_x_end, [x[i] + p1.outer_w_grid, ix2_start + p2.inner_w_grid]
            )
            model.AddMaxEquality(ij_y_start, [y[i], iy2_start])
            model.AddMinEquality(
                ij_y_end, [y[i] + p1.outer_h_grid, iy2_start + p2.inner_h_grid]
            )

            ij_w = model.NewIntVar(0, p2.inner_w_grid, f"ijw_{i}_{j}")
            ij_h = model.NewIntVar(0, p2.inner_h_grid, f"ijh_{i}_{j}")
            model.Add(ij_w == 0).OnlyEnforceIf(both_used.Not())
            model.Add(ij_h == 0).OnlyEnforceIf(both_used.Not())
            model.AddMaxEquality(ij_w, [0, ij_x_end - ij_x_start]).OnlyEnforceIf(
                both_used
            )
            model.AddMaxEquality(ij_h, [0, ij_y_end - ij_y_start]).OnlyEnforceIf(
                both_used
            )

            ij_area = model.NewIntVar(0, p2.inner_w_grid * p2.inner_h_grid, f"ija_{i}_{j}")
            model.AddMultiplicationEquality(ij_area, [ij_w, ij_h])
            ij_areas[(i, j)] = ij_area

    for j, p2 in enumerate(photos):
        inner_area_const = p2.inner_w_grid * p2.inner_h_grid
        overlap_allowed_factor = 0.2 if p2.face_count == 0 else 1.0
        overlap_limit = int(cfg.overlap_max * overlap_allowed_factor * inner_area_const)
        model.Add(areas_outside[j] <= overlap_limit).OnlyEnforceIf(use[j])

        relevant_occlusions = [
            ij_areas[(i, j)] for i in range(j + 1, len(photos)) if (i, j) in ij_areas
        ]
        if relevant_occlusions:
            total_occluded = model.NewIntVar(0, inner_area_const, f"total_occ_{j}")
            model.Add(total_occluded == sum(relevant_occlusions))
            model.Add(total_occluded <= overlap_limit).OnlyEnforceIf(use[j])
            model.Add(total_occluded == 0).OnlyEnforceIf(use[j].Not())

    live_w = live_x2 - live_x1
    live_h = live_y2 - live_y1
    live_area = live_w * live_h
    cell_covered_vars: list[Any] = []
    for cell_y in range(live_y1, live_y2):
        for cell_x in range(live_x1, live_x2):
            per_photo_cover: list[Any] = []
            for i, p in enumerate(photos):
                in_x_start = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_x_start")
                in_x_end = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_x_end")
                in_y_start = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_y_start")
                in_y_end = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_y_end")

                model.Add(x[i] <= cell_x).OnlyEnforceIf(in_x_start)
                model.Add(x[i] > cell_x).OnlyEnforceIf(in_x_start.Not())
                model.Add(x[i] + p.outer_w_grid > cell_x).OnlyEnforceIf(in_x_end)
                model.Add(x[i] + p.outer_w_grid <= cell_x).OnlyEnforceIf(
                    in_x_end.Not()
                )
                model.Add(y[i] <= cell_y).OnlyEnforceIf(in_y_start)
                model.Add(y[i] > cell_y).OnlyEnforceIf(in_y_start.Not())
                model.Add(y[i] + p.outer_h_grid > cell_y).OnlyEnforceIf(in_y_end)
                model.Add(y[i] + p.outer_h_grid <= cell_y).OnlyEnforceIf(
                    in_y_end.Not()
                )

                covers_cell = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_p{i}_cover")
                _equiv_and(
                    covers_cell,
                    [use[i], in_x_start, in_x_end, in_y_start, in_y_end],
                )
                per_photo_cover.append(covers_cell)

            covered = model.NewBoolVar(f"cell_{cell_x}_{cell_y}_covered")
            model.AddBoolOr(per_photo_cover).OnlyEnforceIf(covered)
            model.AddBoolAnd([p.Not() for p in per_photo_cover]).OnlyEnforceIf(
                covered.Not()
            )
            cell_covered_vars.append(covered)

    coverage_score = model.NewIntVar(0, live_area, "cov_score_pool")
    model.Add(coverage_score == sum(cell_covered_vars))

    edge_score = _build_selected_edge_score(model, x, y, use)
    pair_contact_bound = sum(photo_contact_bounds)
    contact_bound = 2 * (page_w + page_h) * len(photos) + pair_contact_bound
    contact_score = model.NewIntVar(0, contact_bound, "contact_score_pool")
    model.Add(contact_score == edge_score + sum(photo_contact_lengths))

    primary_max = live_area * 1000 + contact_bound
    primary_score = model.NewIntVar(0, primary_max, "primary_score")
    model.Add(primary_score == coverage_score * 1000 + contact_score)
    selected_count_var = model.NewIntVar(0, len(photos), "selected_count_pool")
    model.Add(selected_count_var == sum(use))

    objective_weight = len(photos) + 1
    objective_max = primary_max * objective_weight + len(photos)
    objective_score = model.NewIntVar(0, objective_max, "objective_score_pool")
    model.Add(objective_score == primary_score * objective_weight + selected_count_var)
    model.Maximize(objective_score)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.page_time
    solver.parameters.random_seed = seed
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
) -> list[PageLayout]:
    if not photos:
        return []

    if max_pages is not None:
        if max_pages < 1:
            return []

    chunks = _build_incremental_day_chunks(photos, max_add_per_step=10)
    active_chunks: list[list[Photo]] = []
    pages: list[PageLayout] = []
    chunk_idx = 0
    solve_idx = 0
    pinned_remaining = set(pinned_photo_ids or set())

    live_area = (cfg.page_w_grid - 2 * cfg.page_margin_grid) * (
        cfg.page_h_grid - 2 * cfg.page_margin_grid
    )
    target_area = 2 * live_area
    _debug_pool_progress(
        cfg,
        (
            f"start planning: photos={len(photos)} chunks={len(chunks)} "
            f"target_pool_area={target_area}"
        ),
    )

    while (active_chunks or chunk_idx < len(chunks)) and (
        max_pages is None or len(pages) < max_pages
    ):
        if not active_chunks:
            active_chunks.append(chunks[chunk_idx])
            chunk_idx += 1
            _debug_pool_progress(
                cfg,
                (
                    f"seeded active chunks: chunks={len(active_chunks)} "
                    f"pool_size={len(_flatten_photo_chunks(active_chunks))} "
                    f"next_chunk={chunk_idx}/{len(chunks)}"
                ),
            )

        while (
            _estimated_pool_area_for_target(_flatten_photo_chunks(active_chunks), live_area)
            < target_area
            and chunk_idx < len(chunks)
        ):
            active_chunks.append(chunks[chunk_idx])
            chunk_idx += 1
            _debug_pool_progress(
                cfg,
                (
                    f"expanded active chunks: chunks={len(active_chunks)} "
                    f"pool_size={len(_flatten_photo_chunks(active_chunks))} "
                    f"next_chunk={chunk_idx}/{len(chunks)}"
                ),
            )

        forced = pinned_remaining if not pages and pinned_remaining else None
        day_blocks = _day_blocks_from_active_chunks(active_chunks)
        d_prime = _prefix_chunks_for_area(day_blocks, live_area, live_area)
        _debug_pool_progress(
            cfg,
            (
                f"page {len(pages) + 1}: optimistic D'={d_prime} "
                f"active_days={len(day_blocks)}"
            ),
        )

        include_optional_next_day = False
        if d_prime == 1:
            required_days = 1
            _debug_pool_progress(
                cfg,
                (
                    "D'=1: skipping probe; full solve with required day 1 only"
                ),
            )
        else:
            _debug_pool_progress(
                cfg,
                (
                    f"solve attempt #{solve_idx} probe D'={d_prime} "
                    f"require_all=True seed={seed + solve_idx * 2}"
                ),
            )
            probe_ok = _probe_prefix_fit(
                day_blocks,
                d_prime,
                cfg,
                seed=seed + solve_idx * 2,
                force_selected_ids=forced,
            )
            solve_idx += 1

            if probe_ok:
                required_days = min(len(day_blocks), d_prime)
                include_optional_next_day = True
                _debug_pool_progress(
                    cfg,
                    (
                        f"probe pass: requiring D={required_days} days "
                        f"(from D'={d_prime}), adding optional frontier"
                    ),
                )
            else:
                lo = 1
                hi = max(0, d_prime - 1)
                best = 0
                _debug_pool_progress(
                    cfg,
                    (
                        f"probe fail: bsearch D in [1, {hi}] "
                        f"(D'={d_prime})"
                    ),
                )
                while lo <= hi:
                    mid = (lo + hi) // 2
                    _debug_pool_progress(
                        cfg,
                        (
                            f"solve attempt #{solve_idx} bsearch mid={mid} "
                            f"require_all=True seed={seed + solve_idx * 2}"
                        ),
                    )
                    mid_ok = _probe_prefix_fit(
                        day_blocks,
                        mid,
                        cfg,
                        seed=seed + solve_idx * 2,
                        force_selected_ids=forced,
                    )
                    solve_idx += 1
                    if mid_ok:
                        best = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                if best > 0:
                    required_days = best
                    include_optional_next_day = True
                else:
                    required_days = 1
                    include_optional_next_day = False
                    _debug_pool_progress(
                        cfg,
                        "bsearch found no feasible prefix; falling back to required day 1 only",
                    )

        optional_next_day_count = (
            1
            if include_optional_next_day and required_days < len(day_blocks)
            else 0
        )
        required_pool = _flatten_photo_chunks(day_blocks[:required_days])
        optional_pool = _flatten_photo_chunks(
            day_blocks[required_days : required_days + optional_next_day_count]
        )
        solve_pool = required_pool + optional_pool
        required_ids = {p.id for p in required_pool}
        _debug_pool_progress(
            cfg,
            (
                f"solve attempt #{solve_idx} final D={required_days} days "
                f"pool_size={len(solve_pool)} required={len(required_ids)} "
                f"forced={len(forced) if forced is not None else 0} "
                f"seed={seed + solve_idx * 2}"
            ),
        )
        solved = _solve_single_page_pool(
            solve_pool,
            cfg,
            seed=seed + solve_idx * 2,
            require_all=False,
            force_selected_ids=forced,
            required_photo_ids=required_ids,
        )
        solve_idx += 1
        if solved is None:
            if optional_next_day_count:
                required_only_pool = required_pool
                _debug_pool_progress(
                    cfg,
                    (
                        f"solve attempt #{solve_idx} required-only fallback D={required_days} days "
                        f"pool_size={len(required_only_pool)} "
                        f"seed={seed + solve_idx * 2}"
                    ),
                )
                solved = _solve_single_page_pool(
                    required_only_pool,
                    cfg,
                    seed=seed + solve_idx * 2,
                    require_all=False,
                    force_selected_ids=forced,
                    required_photo_ids=required_ids,
                )
                solve_idx += 1

        if solved is None:
            active_pool = _flatten_photo_chunks(active_chunks)
            checkpoint_path = _write_incremental_pool_checkpoint(
                cfg,
                reason="solver_no_feasible_page",
                seed=seed,
                solve_idx=solve_idx,
                chunk_idx=chunk_idx,
                chunks=chunks,
                active_pool=active_pool,
                pages=pages,
                pinned_remaining=pinned_remaining,
            )
            checkpoint_suffix = (
                f" Checkpoint: {checkpoint_path}" if checkpoint_path is not None else ""
            )
            _debug_pool_progress(
                cfg,
                (
                    f"solver failed: pool_size={len(active_pool)} "
                    f"chunk_idx={chunk_idx}/{len(chunks)} D={required_days}{checkpoint_suffix}"
                ),
            )
            raise RuntimeError(
                "Incremental pool solver failed to find a feasible page."
                f"{checkpoint_suffix}"
            )

        pages.append(solved.page)
        selected_ids = solved.selected_photo_ids
        if not selected_ids:
            raise RuntimeError("Incremental pool solver produced empty selection")
        _debug_pool_progress(
            cfg,
            (
                f"committed page {len(pages)}: selected={len(selected_ids)} "
                f"pool_before_trim={len(solve_pool)}"
            ),
        )
        pinned_remaining.difference_update(selected_ids)
        trimmed_chunks: list[list[Photo]] = []
        for chunk in active_chunks:
            remaining = [p for p in chunk if p.id not in selected_ids]
            if remaining:
                trimmed_chunks.append(remaining)
        active_chunks = trimmed_chunks
        active_pool = _flatten_photo_chunks(active_chunks)
        _debug_pool_progress(
            cfg,
            f"pool after trim: size={len(active_pool)} pinned_remaining={len(pinned_remaining)}",
        )

    return pages


# --------------------------- Rendering ---------------------------


def compute_render_offset(
    placement: Placement,
    actual_inner_w_px: float,
    actual_inner_h_px: float,
    page_w_grid: int,
    page_h_grid: int,
    dpi: int,
) -> tuple[float, float]:
    """Compute pixel offset to align photo edges at page boundaries.

    When a photo's grid-snapped bounding box is at the page boundary (right or bottom),
    the actual photo may be smaller than the grid box due to ceiling rounding.
    This function returns an offset to shift the photo so its actual edge aligns
    with the page edge rather than leaving a gap.

    Args:
        placement: The placement with outer/inner GridRects
        actual_inner_w_px: Actual photo width in pixels (before grid snapping)
        actual_inner_h_px: Actual photo height in pixels (before grid snapping)
        page_w_grid: Page width in grid units
        page_h_grid: Page height in grid units
        dpi: Dots per inch for pixel conversion

    Returns:
        (offset_x_px, offset_y_px): Pixel offsets to add to the render position.
        Positive values shift the photo right/down to align with page edges.
        Offsets may be fractional when the actual image is not an integer number
        of grid units.
    """
    from photobook.rect import grid_to_pixels

    offset_x_px = 0
    offset_y_px = 0

    # Grid-snapped inner dimensions in pixels
    grid_inner_w_px = grid_to_pixels(placement.inner.w, dpi)
    grid_inner_h_px = grid_to_pixels(placement.inner.h, dpi)

    # If right edge of outer rect is at page boundary, shift photo right
    # so its actual right edge aligns with the page right edge
    if placement.outer.x2 == page_w_grid:
        # The slack is the difference between grid size and actual size
        offset_x_px = grid_inner_w_px - actual_inner_w_px

    # If bottom edge of outer rect is at page boundary, shift photo down
    # so its actual bottom edge aligns with the page bottom edge
    if placement.outer.y2 == page_h_grid:
        offset_y_px = grid_inner_h_px - actual_inner_h_px

    return (offset_x_px, offset_y_px)


def _composite_page_gpu(pg: PageLayout, cfg: Config, nj: Any, cp: Any) -> Any:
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
            pl, iw_px, ih_px, cfg.page_w_grid, cfg.page_h_grid, cfg.dpi
        )

        ox = grid_to_pixels(pl.outer.x, cfg.dpi) + edge_offset_x
        oy = grid_to_pixels(pl.outer.y, cfg.dpi) + edge_offset_y
        ox_px = int(ox + 0.5)
        oy_px = int(oy + 0.5)
        margin_px = grid_to_pixels(cfg.margin_grid, cfg.dpi)
        ow = iw_px + 2 * margin_px
        oh = ih_px + 2 * margin_px

        box_y1, box_y2 = max(0, oy_px), min(Hpx, oy_px + oh)
        box_x1, box_x2 = max(0, ox_px), min(Wpx, ox_px + ow)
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

        ix = grid_to_pixels(pl.inner.x, cfg.dpi) + edge_offset_x
        iy = grid_to_pixels(pl.inner.y, cfg.dpi) + edge_offset_y
        ix_px = int(ix + 0.5)
        iy_px = int(iy + 0.5)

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

    if cfg.debug_ascii:
        face_fill = cp.array([128, 0, 128], dtype=cp.uint8)
        for pl in pg.placements:
            iw_px = pl.inner_w_px if pl.inner_w_px > 0 else grid_to_pixels(pl.inner.w, cfg.dpi)
            ih_px = pl.inner_h_px if pl.inner_h_px > 0 else grid_to_pixels(pl.inner.h, cfg.dpi)
            edge_offset_x, edge_offset_y = compute_render_offset(
                pl, iw_px, ih_px, cfg.page_w_grid, cfg.page_h_grid, cfg.dpi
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
        canvas = _composite_page_gpu(pg, cfg, nj, cp)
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

def pages_to_json(
    pages: list[PageLayout],
    cfg: Config,
    group_boundaries: Optional[list[int]] = None,
) -> dict[str, Any]:
    from photobook.rect import GRID_INCHES, grid_to_inches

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

    if group_boundaries is None:
        group_boundaries = []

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
        "group_boundaries": group_boundaries,
        "pages": [
            {
                "placements": [
                    {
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
                    for pl in pg.placements
                ]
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


def _resume_path_from_args(resume_arg: Optional[str], out_dir: Path) -> Optional[Path]:
    if resume_arg is None:
        return None
    if resume_arg == "":
        return out_dir / "placements.json"
    return Path(resume_arg)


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


# --------------------------- CLI ---------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate collage-like photo pages (11x14 @ 300DPI) as JPG (quick) and/or PDF (HQ).",
    )
    p.add_argument("input_dir", type=str, help="Directory containing photos")
    p.add_argument("--out", type=str, default="out_photobook", help="Output directory")

    p.add_argument(
        "--format",
        type=str,
        choices=["jpg", "pdf", "both"],
        default="jpg",
        help="Output format (default: jpg)",
    )
    p.add_argument(
        "--pages",
        type=int,
        default=None,
        help="Limit output/reflow/render to the first N pages (default: all)",
    )
    p.add_argument(
        "--heros",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Insert dedicated hero pages after regular page planning (default: False)",
    )
    p.add_argument(
        "--dpi", type=int, default=300, help="DPI for layout/rendering (default: 300)"
    )

    p.add_argument(
        "--overlap",
        type=float,
        default=25.0,
        help="Max fraction (or percent) of any photo that may be covered by higher-z photos (default: 25%%)",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Extra downscale multiplier applied to 3/4/5-inch short-side targets; margin stays fixed",
    )
    p.add_argument(
        "--margin",
        type=float,
        default=0.25,
        help="White margin around each photo in inches (must be multiple of 0.25, default: 0.25)",
    )
    p.add_argument(
        "--page-margin",
        type=float,
        default=0.5,
        help="Blank page margin in inches (must be multiple of 0.25, default: 0.5)",
    )

    p.add_argument(
        "--page-time",
        "--pagetime",
        type=float,
        default=1.0,
        help="Max time in seconds for the second per-page solve pass (default: 1.0)",
    )
    p.add_argument(
        "--processes",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Process workers for planning/merging (default: cpu_count-1)",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=min(32, (os.cpu_count() or 8) * 2),
        help="Threads for EXIF reading (default: min(32, cpu*2))",
    )

    p.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")

    p.add_argument(
        "--faces",
        type=str,
        choices=["insightface", "none"],
        default="insightface",
        help="Face detection backend (default: insightface)",
    )
    p.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-delimited GPU ids for parallel uncached face detection workers (e.g. 0,0,1,1,1,2)",
    )
    p.add_argument(
        "--det-size",
        type=int,
        default=1280,
        help="InsightFace det_size (default: 1280)",
    )
    p.add_argument(
        "--det-thresh",
        type=float,
        default=0.2,
        help="InsightFace det_thresh (lower -> more recall) (default: 0.2)",
    )
    p.add_argument(
        "--lower-bound",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use fast lower-bound heuristic and skip solver/iterative reflow (default: False)",
    )
    p.add_argument(
        "--debug-overlay",
        action="store_true",
        help="Draw face/safe boxes on PNG output",
    )
    p.add_argument(
        "--debug",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print an ASCII representation of the grid (default: False)",
    )
    p.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render image files (JPG/PDF) (default: True)",
    )
    p.add_argument(
        "--layout-json", type=str, default=None, help="Write layout JSON to this path"
    )
    p.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        help="Resume from placements JSON. If provided without a path, uses <out>/placements.json.",
    )

    p.add_argument(
        "--print-requirements",
        action="store_true",
        help="Print dependency names (no versions) and exit",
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


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    if args.print_requirements:
        reqs = [
            "numpy",
            "opencv-python",
            "Pillow",
            "exifread",
            "reportlab",
            "tqdm",
            "insightface",
            "onnxruntime-gpu",
            "ortools",
        ]
        print("\n".join(reqs))
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlap = float(args.overlap)
    if overlap > 1.0:
        overlap = overlap / 100.0
    overlap = clamp(overlap, 0.0, 0.95)

    cfg = Config(
        dpi=int(args.dpi),
        overlap_max=overlap,
        scale=float(args.scale),
        margin_in=float(args.margin),
        page_margin_in=float(args.page_margin),
        page_time=float(args.page_time),
    )

    # Validate grid alignment for dimensions and margins
    from photobook.rect import GRID_INCHES

    for name, val in [
        ("page-width", cfg.page_w_in),
        ("page-height", cfg.page_h_in),
        ("margin", cfg.margin_in),
        ("page-margin", cfg.page_margin_in),
    ]:
        if abs(val % GRID_INCHES) > 1e-5:
            print(
                f"Error: {name} ({val}) must be a multiple of {GRID_INCHES}",
                file=sys.stderr,
            )
            return 1

    cfg.debug_ascii = args.debug
    cfg.render = args.render
    cfg.checkpoint_dir = out_dir
    if args.pages is not None and args.pages < 1:
        print(f"Error: --pages must be >= 1 (got {args.pages})", file=sys.stderr)
        return 1
    resume_path = _resume_path_from_args(args.resume, out_dir)
    pages: list[PageLayout] = []
    heroes: list[Photo] = []
    regular_metas_set: list[Photo] = []
    insert_hero_pages = True

    if resume_path is not None:
        try:
            pages = load_pages_from_json(resume_path, cfg)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
        print(
            f"Resumed placements: {resume_path} "
            f"(pages={len(pages)}, photos={sum(len(pg.placements) for pg in pages)})",
            file=sys.stderr,
        )
        insert_hero_pages = False
    else:
        input_dir = Path(args.input_dir)
        if not input_dir.exists():
            print(f"Input directory does not exist: {input_dir}", file=sys.stderr)
            return 2

        paths = discover_images(input_dir)
        if not paths:
            print("No supported images found.", file=sys.stderr)
            return 1

        # Create a readable key by replacing filesystem-unfriendly chars with underscores
        abs_input = str(input_dir.resolve())
        project_key = "".join([c if c.isalnum() else "_" for c in abs_input]).strip("_")
        cache_base = Path("~/.cache/photobook").expanduser() / project_key
        cache_base.mkdir(parents=True, exist_ok=True)

        meta_cache_path = cache_base / "meta.json"
        cv_cache_path = Path("~/.cache/photobook/faces.json").expanduser()

        meta_cache, meta_mtime = load_cache(meta_cache_path)
        cv_cache, cv_mtime = load_cache(cv_cache_path)

        metas = Photo.read_photos(
            paths, max_workers=int(args.threads), cache=meta_cache, cache_mtime=meta_mtime
        )

        # Face detection (and also determine oriented sizes)
        if args.faces == "insightface":
            records = cv_cache.setdefault("records", {})
            cached = 0
            uncached_jobs: list[tuple[int, str]] = []
            for idx, m in enumerate(metas):
                p = Path(m.path)
                st = p.stat()
                key = _face_cache_key(m.path)
                rec = records.get(key)
                if rec and st.st_mtime <= cv_mtime and "faces" in rec:
                    m.w_px = int(rec.get("w", 0))
                    m.h_px = int(rec.get("h", 0))
                    m.face_boxes_px = [tuple(map(float, bb)) for bb in rec.get("faces", [])]
                    cached += 1
                    continue
                uncached_jobs.append((idx, m.path))

            det_size_valid = (int(args.det_size) // 32) * 32
            det_thresh = float(args.det_thresh)

            with _tqdm(total=len(metas), desc="Faces: detect", unit="img") as pbar:
                if cached:
                    pbar.update(cached)

                if uncached_jobs:
                    if not args.gpus:
                        print(
                            "Error: Face detection requires --gpus for uncached files. "
                            "Provide a GPU list like --gpus 0 or --gpus 0,0,1.",
                            file=sys.stderr,
                        )
                        return 1
                    try:
                        gpu_ids = _parse_gpu_cdl(args.gpus)
                    except ValueError as e:
                        print(f"Error: {e}", file=sys.stderr)
                        return 1
                    shards: list[list[tuple[int, str]]] = [[] for _ in gpu_ids]
                    for job in uncached_jobs:
                        filename = Path(job[1]).name
                        shard_idx = (
                            int(hashlib.sha1(filename.encode("utf-8")).hexdigest(), 16)
                            % len(shards)
                        )
                        shards[shard_idx].append(job)

                    with concurrent.futures.ProcessPoolExecutor(
                        max_workers=len(gpu_ids),
                        mp_context=mp.get_context("spawn"),
                    ) as ex:
                        futures = [
                            ex.submit(
                                _detect_faces_worker, shard, gpu_id, det_size_valid, det_thresh
                            )
                            for shard, gpu_id in zip(shards, gpu_ids)
                            if shard
                        ]
                        for fut in concurrent.futures.as_completed(futures):
                            for idx, w_px, h_px, bbs in fut.result():
                                m = metas[idx]
                                m.w_px = w_px
                                m.h_px = h_px
                                m.face_boxes_px = bbs
                                records[_face_cache_key(m.path)] = {
                                    "w": w_px,
                                    "h": h_px,
                                    "faces": [list(bb) for bb in bbs],
                                }
                                pbar.update(1)
        else:
            from PIL import Image, ImageOps

            for m in tqdm(metas, desc="Sizes: read", unit="img"):
                with Image.open(m.path) as im0:
                    m.w_px, m.h_px = ImageOps.exif_transpose(im0).size
                m.face_boxes_px = []

        save_cache(meta_cache_path, meta_cache)
        save_cache(cv_cache_path, cv_cache)

        for m in metas:
            m.populate_sizes(cfg)

        # Keep processing order deterministic before grouping/hero extraction.
        metas = _sort_photos(metas)

        if args.heros:
            # Extract hero photos (5+ faces with sufficient resolution for large display)
            hero_threshold_in = 8.0  # same as 3+ face threshold
            for m in metas:
                short_px = min(m.w_px, m.h_px)
                if m.face_count >= 5 and short_px / cfg.dpi > hero_threshold_in:
                    heroes.append(m)
                else:
                    regular_metas_set.append(m)

            if heroes:
                print(
                    (
                        f"Hero photos extracted from sorted photos: {len(heroes)} "
                        "(queued for post-limit insertion)"
                    ),
                    file=sys.stderr,
                )
        else:
            regular_metas_set = metas

        photo_map = {m.id: m for m in regular_metas_set}
        if args.lower_bound:
            from photobook.lower_bound import solve_pages_lower_bound

            pages = solve_pages_lower_bound(
                regular_metas_set,
                cfg,
                seed=int(args.seed),
                processes=int(args.processes),
                max_pages=args.pages,
            )
        else:
            pages = plan_pages_for_photos(
                regular_metas_set,
                cfg,
                seed=int(args.seed),
                max_pages=args.pages,
            )
            pages = reflow_pages_with_page_time(
                pages, photo_map, cfg, reflow_terminal=True
            )
        if not pages and not (args.heros and heroes):
            print("No pages produced.", file=sys.stderr)
            return 1

    # Cap regular pages first. Hero pages are inserted only after this.
    pages = _apply_page_limit(pages, args.pages)

    if args.heros and heroes and insert_hero_pages:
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

    placements_path = out_dir / "placements.json"
    write_pages_json(placements_path, pages, cfg)
    print(f"Wrote placements: {placements_path}", file=sys.stderr)

    # Optional layout JSON
    if args.layout_json:
        payload = pages_to_json(pages, cfg)
        Path(args.layout_json).write_text(json.dumps(payload, indent=2), "utf-8")

    # Render
    if cfg.debug_ascii:
        render_ascii_debug(pages, cfg)

    if not cfg.render:
        return 0

    if args.format in ("jpg", "both"):
        jpg_dir = out_dir / "quick_jpg"
        render_gpu_jpg_pages(pages, cfg, jpg_dir)

    if args.format in ("pdf", "both"):
        pdf_path = out_dir / "photobook.pdf"
        render_pdf(pages, cfg, pdf_path)

    print(f"Done. Pages: {len(pages)}. Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
