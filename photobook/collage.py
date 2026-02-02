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
  - Layout planning is multiprocessing by day-groups of --groupsize days.
  - Merging groups is done in parallel hierarchically, reflowing boundary pages
    (last 2 of left + first 2 of right).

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
from dataclasses import dataclass, field
import datetime as dt
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Optional

from tqdm import tqdm

from photobook.photo import Photo
from photobook.rect import GridRect, Rect, inches_to_grid

# --------------------------- Geometry helpers ---------------------------


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def rect_intersects_or_touches(a: Rect, b: Rect) -> bool:
    return not (a.x2 < b.x or b.x2 < a.x or a.y2 < b.y or b.y2 < a.y)


def _conservative_probe_outer_dims_from_photos(
    cfg: Config, photos: list[Photo]
) -> tuple[int, int]:
    """Return conservative (minimum) square outer dimensions in grid units."""
    if not photos:
        side = 2 * cfg.margin_grid + 1
        return side, side
    # Use the smallest dimension across all photos to ensure a square probe
    side = min(min(m.outer_w_grid, m.outer_h_grid) for m in photos)
    return side, side


def _conservative_probe_outer_dims_from_placements(
    cfg: Config, placements: list[Placement]
) -> tuple[int, int]:
    """Return conservative (minimum) square outer dimensions in grid units."""
    if not placements:
        side = 2 * cfg.margin_grid + 1
        return side, side
    # Use the smallest dimension across all placements to ensure a square probe
    side = min(min(pl.outer.w, pl.outer.h) for pl in placements)
    return side, side


def natural_sort_key(s: str) -> list[Any]:
    """Key for natural sorting (e.g., '2' before '10')."""
    return [
        int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)
    ]


def _sort_photos(photos: list[Photo]) -> list[Photo]:
    """Consistent sort key: chronological with filename tiebreak."""
    return sorted(photos, key=lambda m: (m.capture_dt, m.path))


# --------------------------- Interval helpers (edge coverage) ---------------------------


# Intervals now use integer grid units
Interval = tuple[int, int]


def _merge_intervals(intervals: list[Interval]) -> list[Interval]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda t: (t[0], t[1]))
    merged: list[Interval] = []
    cur_a, cur_b = intervals[0]
    for a, b in intervals[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            merged.append((cur_a, cur_b))
            cur_a, cur_b = a, b
    merged.append((cur_a, cur_b))
    return merged


def add_interval(intervals: list[Interval], new_iv: Interval) -> list[Interval]:
    """Adds an interval to a list and merges overlapping ones."""
    a, b = new_iv
    if b <= a:
        return intervals
    intervals = intervals + [(a, b)]
    return _merge_intervals(intervals)


def interval_union_length(intervals: list[Interval]) -> int:
    """Return total length of merged intervals in grid units."""
    total = 0
    for a, b in _merge_intervals(intervals):
        total += b - a
    return total


def interval_delta(intervals: list[Interval], new_iv: Interval) -> int:
    """Additional length contributed by new_iv, given existing intervals."""
    a, b = new_iv
    if b <= a:
        return 0
    merged = _merge_intervals(intervals)
    covered = 0
    for x, y in merged:
        if y <= a:
            continue
        if x >= b:
            break
        covered += min(b, y) - max(a, x)
    return (b - a) - covered


def interval_complement(intervals: list[Interval], lo: int, hi: int) -> list[Interval]:
    """Complement of union(intervals) within [lo,hi]."""
    if hi <= lo:
        return []
    merged = _merge_intervals(
        [(max(lo, min(hi, a)), max(lo, min(hi, b))) for a, b in intervals]
    )
    merged = [(a, b) for a, b in merged if b > a]
    out: list[Interval] = []
    cur = lo
    for a, b in merged:
        if a > cur:
            out.append((cur, a))
        cur = max(cur, b)
    if cur < hi:
        out.append((cur, hi))
    return out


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

    # debug overlays
    show_grid: bool = False
    debug_ascii: bool = False

    # placement search (per-photo)
    candidates_per_photo: int = 220
    max_photos_per_page: int = 30

    # scoring (per-candidate placement; still used by try_place_photo)
    w_edge: float = 7.0
    w_overlap: float = 1.2
    w_cover: float = 28.0

    # edge coverage target (soft) for the live area (inside page_margin_in)
    edge_target: float = 0.97

    # ---------------------------
    # NEW: page-level planning knobs
    # ---------------------------

    # If a page comes out "weak" (low coverage) we expand the candidate window and retry,
    # keeping the best page found.
    page_window_max_expansions: int = 2
    page_window_growth: float = 1.7

    # Beam search parameters (bigger => better but more expensive)
    beam_width: int = 12

    # For each partial state, we don't try *all* photos; we shortlist by area / time / random.
    beam_k_area: int = 10
    beam_k_time: int = 10
    beam_k_random: int = 8

    # Early-stop: once a partial page is already good enough, don't keep expanding it.
    page_stop_cover: float = 0.94
    page_stop_min_photos: int = 6

    # Page-level score weights (coverage dominates)
    page_score_w_cover: float = 1000.0
    page_score_w_edge: float = 250.0
    page_score_w_edge_min: float = 250.0
    page_score_w_count: float = 1.0

    # ---------------------------
    # NEW: group-level planning
    # ---------------------------
    group_page_penalty: float = 200.0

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


@dataclass
class PageLayout:
    placements: list[Placement]
    probe_w_grid: int = 0
    probe_h_grid: int = 0


@dataclass
class GroupLayout:
    pages: list[PageLayout]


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
    files.sort()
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

    # Probe dimensions in grid units (smallest photo outer dims for pre-filtering)
    probe_w_grid: int = 0
    probe_h_grid: int = 0

    # Valid placement locations in grid units
    valid_locations: list[tuple[int, int]] = field(default_factory=list)
    _valid_locations_dirty: bool = True

    # Edge coverage intervals in grid units
    top_cov: list[Interval] = field(default_factory=list)
    bottom_cov: list[Interval] = field(default_factory=list)
    left_cov: list[Interval] = field(default_factory=list)
    right_cov: list[Interval] = field(default_factory=list)

    attempted: set[int] = field(default_factory=set)

    # Coverage grid (cells within live area)
    grid_nx: int = 0
    grid_ny: int = 0
    grid_total: int = 0
    covered_cells: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        live = self.live_rect()
        self.grid_nx = live.w
        self.grid_ny = live.h
        self.grid_total = self.grid_nx * self.grid_ny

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

    def mark_valid_locations_dirty(self) -> None:
        self._valid_locations_dirty = True

    def ensure_valid_locations(self) -> None:
        if not self._valid_locations_dirty:
            return
        self.rebuild_valid_locations()

    def rebuild_valid_locations(self) -> None:
        """Exhaustively scan the grid to identify potential (x, y) coordinates for photo placement.

        This method performs a full O(Width * Height) scan of the layout grid to find valid
        top-left coordinates for a 'probe' rectangle (the smallest photo's dimensions).
        It filters candidates based on page boundaries, face safety zones, and existing
        photo occlusion limits.

        The resulting `valid_locations` list is used as a master pool from which specific
        photo placements are sampled and validated.
        """
        self.valid_locations = []
        self._valid_locations_dirty = False

        cfg = self.cfg

        # Calculate inner dimensions for the probe to check visibility constraints.
        inner_w_grid = self.probe_w_grid - 2 * cfg.margin_grid
        inner_h_grid = self.probe_h_grid - 2 * cfg.margin_grid

        # Determine the search window in grid units.
        # Candidates can start outside the physical page (up to off_page_margin_grid).
        m = cfg.off_page_margin_grid
        x_min = -m
        x_max = cfg.page_w_grid - self.probe_w_grid + m
        y_min = -m
        y_max = cfg.page_h_grid - self.probe_h_grid + m

        live = self.live_rect()
        inner_area = inner_w_grid * inner_h_grid
        min_visible = int((1.0 - cfg.overlap_max) * inner_area)

        # Nested loops over the discrete integer grid.
        for iy in range(y_min, y_max + 1):
            for ix in range(x_min, x_max + 1):
                outer = GridRect(ix, iy, self.probe_w_grid, self.probe_h_grid)
                inner = GridRect(
                    ix + cfg.margin_grid,
                    iy + cfg.margin_grid,
                    inner_w_grid,
                    inner_h_grid,
                )

                # Pruning 1: Must actually touch the live area (inside page margins).
                if outer.intersection_area(live) <= 0:
                    continue

                # Pruning 2: The 'inner' photo area must not be cropped by the page
                # edge more than the allowed overlap_max.
                visible_inner = inner.intersection_area(live)
                if visible_inner < min_visible:
                    continue

                # Pruning 3: Check against all existing placements on this page.
                def is_valid() -> bool:
                    # Check against all existing placements on this page.
                    for pl in self.placements:
                        # 3a: Must not overlap the face-safe buffer of any existing photo.
                        for rs in pl.face_safe_rects_page:
                            if outer.intersects(rs):
                                return False

                        # 3b: Must not occlude an existing photo beyond its allowed limit.
                        # This protects lower-z photos from being completely buried.
                        add_cov = outer.intersection_area(pl.inner)
                        overlap_allowed_existing = cfg.overlap_max * (
                            0.2 if pl.face_count == 0 else 1.0
                        )
                        max_occlude = int(overlap_allowed_existing * pl.inner_area)
                        if (pl.occluded_area_est + add_cov) > max_occlude:
                            return False
                    return True

                if is_valid():
                    self.valid_locations.append((ix, iy))

    def edge_stats(self) -> dict[str, Any]:
        live = self.live_rect()
        w, h = live.w, live.h
        ratios = {
            "top": interval_union_length(self.top_cov) / w,
            "bottom": interval_union_length(self.bottom_cov) / w,
            "left": interval_union_length(self.left_cov) / h,
            "right": interval_union_length(self.right_cov) / h,
        }
        return {
            "ratios": ratios,
            "mean": sum(ratios.values()) / 4.0,
            "min": min(ratios.values()),
        }

    def coverage_frac(self) -> float:
        if self.grid_total <= 0:
            return 0.0
        return len(self.covered_cells) / self.grid_total

    def candidate_bounds(self, photo: Photo) -> tuple[int, int, int, int]:
        """Return (x_min, x_max, y_min, y_max) in grid units for candidate placements."""
        m = self.cfg.off_page_margin_grid
        return (
            -m,
            self.cfg.page_w_grid - photo.outer_w_grid + m,
            -m,
            self.cfg.page_h_grid - photo.outer_h_grid + m,
        )

    def _cells_for_rect(self, r: GridRect) -> set[int]:
        """Return set of cell indices covered by GridRect r within the live area."""
        live = self.live_rect()
        inter = r.intersection(live)
        if inter is None:
            return set()

        # Convert to live-relative coordinates
        x0 = inter.x - live.x
        y0 = inter.y - live.y
        x1 = x0 + inter.w - 1
        y1 = y0 + inter.h - 1

        out: set[int] = set()
        for yy in range(y0, y1 + 1):
            base = yy * self.grid_nx
            for xx in range(x0, x1 + 1):
                out.add(base + xx)
        return out

    def coverage_delta_area(self, r: GridRect) -> int:
        """Return number of new cells covered by r (in grid units squared)."""
        if self.grid_total <= 0:
            return 0
        new_cells = self._cells_for_rect(r) - self.covered_cells
        return len(new_cells)

    def add_covered(self, r: GridRect) -> None:
        """Mark cells covered by r as covered."""
        self.covered_cells |= self._cells_for_rect(r)

    def recalculate_occlusions(self) -> None:
        """Recalculate occluded_area_est for all placements based on current positions."""
        for i, pl in enumerate(self.placements):
            pl.occluded_area_est = 0
            # A photo is occluded by photos with a HIGHER z-order (higher index)
            for later_pl in self.placements[i + 1 :]:
                pl.occluded_area_est += later_pl.outer.intersection_area(pl.inner)

    def update_edge_coverage(self, outer: GridRect) -> None:
        """Update edge coverage intervals based on outer rect (in grid units)."""
        live = self.live_rect()
        L, T, R, B = live.x, live.y, live.x2, live.y2

        # Top edge y=T
        if outer.y <= T < outer.y2:
            a = max(L, min(R, outer.x))
            b = max(L, min(R, outer.x2))
            if b > a:
                self.top_cov = add_interval(self.top_cov, (a, b))

        # Bottom edge y=B
        if outer.y < B <= outer.y2:
            a = max(L, min(R, outer.x))
            b = max(L, min(R, outer.x2))
            if b > a:
                self.bottom_cov = add_interval(self.bottom_cov, (a, b))

        # Left edge x=L
        if outer.x <= L < outer.x2:
            a = max(T, min(B, outer.y))
            b = max(T, min(B, outer.y2))
            if b > a:
                self.left_cov = add_interval(self.left_cov, (a, b))

        # Right edge x=R
        if outer.x < R <= outer.x2:
            a = max(T, min(B, outer.y))
            b = max(T, min(B, outer.y2))
            if b > a:
                self.right_cov = add_interval(self.right_cov, (a, b))


def _max_off_in(photo: Photo, cfg: Config) -> float:
    return float(cfg.off_page_margin_in)


def _candidate_score(photo: Photo, page: PageState, outer: GridRect) -> float:
    cfg = page.cfg
    live = page.live_rect()

    # Edge coverage gain (on the live-area boundary, not the physical page edge)
    gain = 0
    L, T, R, B = live.x, live.y, live.x2, live.y2
    if outer.y <= T < outer.y2:
        a = max(L, min(R, outer.x))
        b = max(L, min(R, outer.x2))
        if b > a:
            gain += interval_delta(page.top_cov, (a, b))
    if outer.y < B <= outer.y2:
        a = max(L, min(R, outer.x))
        b = max(L, min(R, outer.x2))
        if b > a:
            gain += interval_delta(page.bottom_cov, (a, b))
    if outer.x <= L < outer.x2:
        a = max(T, min(B, outer.y))
        b = max(T, min(B, outer.y2))
        if b > a:
            gain += interval_delta(page.left_cov, (a, b))
    if outer.x < R <= outer.x2:
        a = max(T, min(B, outer.y))
        b = max(T, min(B, outer.y2))
        if b > a:
            gain += interval_delta(page.right_cov, (a, b))

    # Encourage some overlap with existing photos (collage feel)
    overlap_area = 0
    for pl in page.placements:
        overlap_area += outer.intersection_area(pl.outer)
    overlap_frac = float(overlap_area) / float(outer.area)

    # Strongly reward covering previously-uncovered live-area space
    cover_gain_area = page.coverage_delta_area(outer)

    return (
        cfg.w_edge * float(gain)
        + cfg.w_overlap * overlap_frac
        + cfg.w_cover * float(cover_gain_area)
    )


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

    # Ensure at least (1 - overlap_allowed) of the inner area remains visible in the live area.
    inner_area = inner.area
    visible_inner = inner.intersection_area(live)
    min_visible = int((1.0 - overlap_allowed) * inner_area)
    if visible_inner < min_visible:
        return fail(
            f"Insufficient visibility: {visible_inner} grid units visible, "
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

    # If photos overlap, the overlap should not come within face_safe of faces in either photo.
    for pl in page.placements:
        if pl.photo_id == ignore_photo_id or not outer.intersects(pl.outer):
            continue
        for i_f, rs in enumerate(face_safe):
            if pl.outer.intersects(rs):
                return fail(
                    f"New photo's face {i_f} safe zone {rs} is occluded by photo {pl.path}"
                )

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
                f"Occlusion limit exceeded for {pl.path}: "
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


def try_place_photo(
    photo: Photo,
    page: PageState,
    rng: random.Random,
    *,
    exhaustive_candidates: bool = False,
) -> Optional[Placement]:
    best: Optional[Placement] = None
    best_score = -1e18

    page.ensure_valid_locations()
    if not page.valid_locations:
        return None

    candidate_locations = (
        page.valid_locations
        if exhaustive_candidates
        else rng.sample(
            page.valid_locations,
            min(len(page.valid_locations), 200),
        )
    )

    for x, y in candidate_locations:
        cand = _placement_valid(photo, page, x, y)
        if cand is None:
            continue
        score = _candidate_score(photo, page, cand.outer)
        if score > best_score:
            best_score = score
            best = cand

    return best


def add_placement_to_page(page: PageState, placement: Placement) -> None:
    # Update occluded area for existing placements (in grid units squared)
    for pl in page.placements:
        add_cov = placement.outer.intersection_area(pl.inner)
        pl.occluded_area_est += add_cov

    page.placements.append(placement)
    page.update_edge_coverage(placement.outer)
    page.add_covered(placement.outer)
    page.mark_valid_locations_dirty()


def _page_score(page: PageState, cfg: Config) -> float:
    """Compute a score for a page based on coverage, edge coverage, and photo count."""
    stats = page.edge_stats()
    return (
        cfg.page_score_w_cover * page.coverage_frac()
        + cfg.page_score_w_edge * stats["mean"]
        + cfg.page_score_w_edge_min * stats["min"]
        + cfg.page_score_w_count * float(len(page.placements))
    )


def _group_score_components(
    pages: list[PageState],
    meta_by_id: dict[int, Photo],
    cfg: Config,
) -> tuple[float, float]:
    """Returns (spatial_mean, page_penalty).

    All calculations use grid units (integers) for positions and areas.
    """
    pages = [p for p in pages if p.placements]
    if not pages:
        return -1e30, 0.0

    spatial_scores = [_page_score(p, cfg) for p in pages]
    spatial_mean = sum(spatial_scores) / float(len(spatial_scores))

    # Quadratic page penalty
    num_pages = len(pages)
    page_penalty = cfg.group_page_penalty * (float(num_pages) ** 2)

    return spatial_mean, page_penalty


def _group_score(
    pages: list[PageState],
    meta_by_id: dict[int, Photo],
    cfg: Config,
) -> float:
    s, p = _group_score_components(pages, meta_by_id, cfg)
    return s - p


def _placement_clone_reset(pl: Placement) -> Placement:
    return Placement(
        photo_id=pl.photo_id,
        path=pl.path,
        face_count=pl.face_count,
        outer=pl.outer,
        inner=pl.inner,
        face_rects_page=list(pl.face_rects_page),
        face_safe_rects_page=list(pl.face_safe_rects_page),
        inner_area=pl.inner_area,
        occluded_area_est=0,
        inner_w_px=pl.inner_w_px,
        inner_h_px=pl.inner_h_px,
    )


def _rebuild_page_from_placements(
    cfg: Config,
    placements: list[Placement],
    probe_w_grid: int,
    probe_h_grid: int,
) -> PageState:
    page = PageState(cfg=cfg, probe_w_grid=probe_w_grid, probe_h_grid=probe_h_grid)
    for pl in placements:
        add_placement_to_page(page, _placement_clone_reset(pl))
    return page


def _compact_pages(pages: list[PageState]) -> list[PageState]:
    return [p for p in pages if p.placements]


def _get_engaged_edges(
    outer: GridRect, others: list[GridRect], W: int, H: int
) -> set[str]:
    """Returns a set of edges ('L','R','T','B') that are adjacent to or overlapping
    the page boundaries or another photo's edge."""
    engaged: set[str] = set()

    # Check page boundaries
    if outer.x <= 0:
        engaged.add("L")
    if outer.x2 >= W:
        engaged.add("R")
    if outer.y <= 0:
        engaged.add("T")
    if outer.y2 >= H:
        engaged.add("B")

    for other in others:
        # Check if rectangles touch or overlap
        if outer.x2 < other.x or other.x2 < outer.x:
            continue
        if outer.y2 < other.y or other.y2 < outer.y:
            continue
        # Check adjacency/overlap for each edge
        if outer.x == other.x2 or (other.x < outer.x < other.x2):
            engaged.add("L")
        if outer.x2 == other.x or (other.x < outer.x2 < other.x2):
            engaged.add("R")
        if outer.y == other.y2 or (other.y < outer.y < other.y2):
            engaged.add("T")
        if outer.y2 == other.y or (other.y < outer.y2 < other.y2):
            engaged.add("B")
    return engaged


def _tighten_photo(
    photo: Photo,
    page: PageState,
    placement_idx: int,
    rng: random.Random,
) -> None:
    """Slide a photo in directions where it is not engaged until it hits a constraint."""
    cfg = page.cfg
    W, H = cfg.page_w_grid, cfg.page_h_grid

    # We work on the placement in-place
    pl = page.placements[placement_idx]

    # Directions to try: left, right, top, bottom
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    rng.shuffle(directions)

    others = [p.outer for i, p in enumerate(page.placements) if i != placement_idx]

    for dx, dy in directions:
        # Check if this side is already engaged
        side = ""
        if dx == -1:
            side = "L"
        elif dx == 1:
            side = "R"
        elif dy == -1:
            side = "T"
        elif dy == 1:
            side = "B"

        engaged = _get_engaged_edges(pl.outer, others, W, H)
        if side in engaged:
            continue

        # Slide incrementally
        cur_x, cur_y = pl.outer.x, pl.outer.y
        while True:
            nx, ny = cur_x + dx, cur_y + dy

            # 1. Check if the move is valid for the photo itself
            new_pl = _placement_valid(photo, page, nx, ny, ignore_photo_id=photo.id)
            if new_pl is None:
                break

            # 2. Check if moving this photo violates occlusion limits of photos underneath
            valid_move = True
            for i in range(placement_idx):
                under_pl = page.placements[i]
                # Calculate what the new occlusion would be
                other_occlusion = 0
                for j, peer in enumerate(page.placements):
                    if j <= i:
                        continue
                    peer_rect = new_pl.outer if j == placement_idx else peer.outer
                    other_occlusion += peer_rect.intersection_area(under_pl.inner)

                limit = cfg.overlap_max * (0.2 if under_pl.face_count == 0 else 1.0)
                if other_occlusion > int(limit * under_pl.inner_area):
                    valid_move = False
                    break

            if not valid_move:
                break

            # Update the placement in the page state
            cur_x, cur_y = nx, ny
            page.placements[placement_idx] = new_pl
            pl = new_pl


def _tighten_new_placement(
    photo: Photo,
    page: PageState,
    placement: Placement,
    rng: random.Random,
) -> Placement:
    """Initial tightening for a new placement before it is added to the page list."""
    # We use a temporary PageState to leverage the slide logic
    temp_page = PageState(cfg=page.cfg)
    for pl in page.placements:
        temp_page.placements.append(_placement_clone_reset(pl))

    temp_page.placements.append(placement)
    _tighten_photo(photo, temp_page, len(temp_page.placements) - 1, rng)
    return temp_page.placements[-1]


def _init_pages_greedy(
    photos: list[Photo],
    cfg: Config,
    rng: random.Random,
    *,
    probe_w_grid: int = 0,
    probe_h_grid: int = 0,
) -> list[PageState]:
    pages: list[PageState] = []
    cur = PageState(cfg=cfg, probe_w_grid=probe_w_grid, probe_h_grid=probe_h_grid)

    def _candidate_fixed_positions(
        photo: Photo, page: PageState
    ) -> list[tuple[int, int]]:
        """Return a few stable candidate positions (corners/center) in grid units."""
        cfg = page.cfg
        m = cfg.off_page_margin_grid
        W, H = cfg.page_w_grid, cfg.page_h_grid
        pw, ph = photo.outer_w_grid, photo.outer_h_grid
        return [
            (-m, -m),
            (W - pw + m, -m),
            (-m, H - ph + m),
            (W - pw + m, H - ph + m),
            ((W - pw) // 2, (H - ph) // 2),
        ]

    def _attempt(photo: Photo, page: PageState) -> Optional[Placement]:
        pl = try_place_photo(photo, page, rng)
        if pl:
            return pl
        for x, y in _candidate_fixed_positions(photo, page):
            pl = _placement_valid(photo, page, x, y)
            if pl:
                return pl
        return None

    for m in _sort_photos(photos):
        placement = _attempt(m, cur)
        if placement is None and cur.placements:
            pages.append(cur)
            cur = PageState(
                cfg=cfg, probe_w_grid=probe_w_grid, probe_h_grid=probe_h_grid
            )
            placement = _attempt(m, cur)

        if placement is None:
            print(f"Warning: Skipping unplaceable photo: {m.path}", file=sys.stderr)
            continue

        placement = _tighten_new_placement(m, cur, placement, rng)
        add_placement_to_page(cur, placement)

    if cur.placements:
        pages.append(cur)
    return _compact_pages(pages)


def _attempt_delete_specific_page(
    pages: list[PageState],
    chosen_idx: int,
    meta_by_id: dict[int, Photo],
    rng: random.Random,
    *,
    exhaustive_candidates: bool,
) -> Optional[list[PageState]]:
    """Attempt to delete the page at chosen_idx and distribute its photos to others."""
    if len(pages) <= 1:
        return None

    src_page = pages[chosen_idx]
    photos_to_move = [meta_by_id[pl.photo_id] for pl in src_page.placements]

    # Try to distribute to other pages, starting with adjacent and expanding
    other_indices = [i for i in range(len(pages)) if i != chosen_idx]
    other_indices.sort(key=lambda x: abs(x - chosen_idx))

    # Create clones of other pages to attempt placement
    new_pages: list[Optional[PageState]] = [
        (
            _rebuild_page_from_placements(
                p.cfg,
                p.placements,
                p.probe_w_grid,
                p.probe_h_grid,
            )
            if i != chosen_idx
            else None
        )
        for i, p in enumerate(pages)
    ]

    for m in photos_to_move:
        placed = False
        for target_idx in other_indices:
            dst = new_pages[target_idx]
            pl = try_place_photo(
                m, dst, rng, exhaustive_candidates=exhaustive_candidates
            )
            if pl:
                add_placement_to_page(dst, pl)
                placed = True
                break
        if not placed:
            return None  # Abort delete: one photo couldn't find a home

    return [p for p in new_pages if p is not None]


def _propose_delete_page(
    pages: list[PageState],
    meta_by_id: dict[int, Photo],
    cfg: Config,
    rng: random.Random,
    *,
    exhaustive_candidates: bool,
) -> Optional[list[PageState]]:
    pages = _compact_pages(pages)
    if len(pages) <= 1:
        return None

    # Probability based on area coverage (sorted asc)
    # Page in 1st place (least covered) has 0.5, 2nd 0.25, etc.
    scored_indices = []
    for idx, p in enumerate(pages):
        cov = len(p.covered_cells) / max(1, p.grid_total)
        scored_indices.append((cov, idx))
    scored_indices.sort()  # Ascending coverage

    r = rng.random()
    chosen_idx = scored_indices[-1][1]
    acc = 0.0
    for i, (_, idx) in enumerate(scored_indices):
        prob = 0.5 ** (i + 1)
        acc += prob
        if r <= acc:
            chosen_idx = idx
            break

    return _attempt_delete_specific_page(
        pages, chosen_idx, meta_by_id, rng, exhaustive_candidates=exhaustive_candidates
    )


def _tighten_pages(
    pages: list[PageState],
    meta_by_id: dict[int, Photo],
    cfg: Config,
    rng: random.Random,
) -> list[PageState]:
    """In-context tightening: nudge each photo without clearing the page."""
    for p in pages:
        # Perform multiple passes of sliding
        for _ in range(2):
            indices = list(range(len(p.placements)))
            rng.shuffle(indices)
            for idx in indices:
                pl = p.placements[idx]
                photo = meta_by_id[pl.photo_id]
                _tighten_photo(photo, p, idx, rng)

        # After sliding, we must update all derived spatial states and occlusion counts
        placements = p.placements
        p.placements = []
        p.covered_cells.clear()
        p.top_cov.clear()
        p.bottom_cov.clear()
        p.left_cov.clear()
        p.right_cov.clear()
        for pl in placements:
            add_placement_to_page(p, _placement_clone_reset(pl))

        # Ensure occlusion limits are strictly respected after re-adding
        p.recalculate_occlusions()

    return pages


def _optimize_pages(
    initial_pages: list[PageState],
    meta_by_id: dict[int, Photo],
    cfg: Config,
    rng: random.Random,
) -> list[PageState]:
    pages = _compact_pages(initial_pages)

    # Tightening and deletion loop
    print("Optimizing: tightening and deleting pages...", file=sys.stderr)
    pages = _tighten_pages(pages, meta_by_id, cfg, rng)

    # Attempt to delete each page once.
    # We iterate backwards so that if we delete a page, the remaining indices of
    # pages we haven't tried yet stay valid (or we just refresh the list).
    i = 0
    while i < len(pages):
        deleted_proposal = _attempt_delete_specific_page(
            pages, i, meta_by_id, rng, exhaustive_candidates=True
        )
        if deleted_proposal is not None:
            pages = deleted_proposal
            print(f"  Page deleted. New count: {len(pages)}", file=sys.stderr)
            # After a successful deletion, we don't increment i because the "next"
            # page has shifted into current index i.
            pages = _tighten_pages(pages, meta_by_id, cfg, rng)
            continue
        i += 1

    best_pages = pages

    # Report final components
    all_placements = [pl for pg in best_pages for pl in pg.placements]
    edge_stats = [p.edge_stats() for p in best_pages]
    med_cov = 0.0
    min_cov = 0.0
    if edge_stats:
        import statistics

        means = [s["mean"] for s in edge_stats]
        med_cov = statistics.median(means)
        min_cov = min(means)

    # Note: Using a placeholder for group N since _optimize_pages doesn't know its index.
    area_stats = [p.coverage_frac() for p in best_pages]
    import statistics

    med_area = statistics.median(area_stats) if area_stats else 0.0
    min_area = min(area_stats) if area_stats else 0.0

    print(
        f"Group summary: Pages={len(best_pages)}, Photos={len(all_placements)}/{len(meta_by_id)}, "
        f"{med_area * 100:.0f}%/{min_area * 100:.0f}% median/min area covered, "
        f"{med_cov * 100:.0f}%/{min_cov * 100:.0f}% median/min edge covered",
        file=sys.stderr,
    )

    return best_pages


class CPSatPlacer:
    def __init__(self, photos: list[Photo], cfg: Config):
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

        # Upper bound on pages: one photo per page
        self.max_pages = len(photos)

    def solve(self) -> list[PageLayout]:
        from ortools.sat.python import cp_model

        model = self.model
        cfg = self.cfg

        # Variables: which page is photo i on?
        photo_page = [
            model.NewIntVar(0, self.max_pages - 1, f"p_{i}")
            for i in range(len(self.photos))
        ]
        # Coordinates on the page (including off-page margin)
        x = [
            model.NewIntVar(-self.m, self.page_w + self.m, f"x_{i}")
            for i in range(len(self.photos))
        ]
        y = [
            model.NewIntVar(-self.m, self.page_h + self.m, f"y_{i}")
            for i in range(len(self.photos))
        ]

        # Page usage helpers
        page_used = [model.NewBoolVar(f"used_{j}") for j in range(self.max_pages)]
        for i in range(len(self.photos)):
            # Hard constraint: The page assigned to photo i must be marked as used.
            # This ensures the solver cannot "skip" photos by assigning them to unused pages.
            model.AddElement(photo_page[i], page_used, 1)

        # Symmetry breaking: page j can only be used if j-1 is used
        for j in range(1, self.max_pages):
            model.AddImplication(page_used[j], page_used[j - 1])

        # Overlap and Face Constraints
        ij_areas = {}  # (i, j) -> IntVar for area of i.outer intersecting j.inner

        for i, p1 in enumerate(self.photos):
            # 1. Live area intersection (outer must touch the live rect)
            live_x1, live_y1 = self.lm, self.lm
            live_x2, live_y2 = self.page_w - self.lm, self.page_h - self.lm

            # Intersection check: outer.x < live.x2 AND outer.x2 > live.x1 ...
            model.Add(x[i] < live_x2)
            model.Add(x[i] + p1.outer_w_grid > live_x1)
            model.Add(y[i] < live_y2)
            model.Add(y[i] + p1.outer_h_grid > live_y1)

            # 2. Visibility/cropping constraint (must intersect live_rect sufficiently)
            inner_w = p1.inner_w_grid
            inner_h = p1.inner_h_grid
            overlap_allowed = cfg.overlap_max * (0.2 if p1.face_count == 0 else 1.0)
            min_visible_area = int((1.0 - overlap_allowed) * (inner_w * inner_h))

            # Inner rect start positions
            ix_start = x[i] + cfg.margin_grid
            iy_start = y[i] + cfg.margin_grid

            # Bounds for live_rect: [lm, page_w - lm]
            l_min_x, l_max_x = self.lm, self.page_w - self.lm
            l_min_y, l_max_y = self.lm, self.page_h - self.lm

            # To keep it efficient, ensure the inner rect is not entirely outside live_rect
            model.Add(ix_start < l_max_x)
            model.Add(ix_start + inner_w > l_min_x)
            model.Add(iy_start < l_max_y)
            model.Add(iy_start + inner_h > l_min_y)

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

            v_area = model.NewIntVar(0, inner_w * inner_h, f"va_{i}")
            model.AddMultiplicationEquality(v_area, [v_w, v_h])
            model.Add(v_area >= min_visible_area)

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

                # 3. Face-safe bidirectional & Z-order occlusion
                # If i > j, i is on top of j.
                if i > j:
                    # i cannot overlap faces of j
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

                    # i cannot overlap its OWN faces with j.outer (bidirectional safety)
                    for fr in p1.face_rects_grid:
                        safe_r = fr.expanded(cfg.face_safe_grid)
                        b_left = model.NewBoolVar(f"ofbl_{i}_{j}")
                        model.Add(
                            x[j] + p2.outer_w_grid <= x[i] + cfg.margin_grid + safe_r.x
                        ).OnlyEnforceIf([same_page, b_left])
                        b_right = model.NewBoolVar(f"ofbr_{i}_{j}")
                        model.Add(
                            x[j] >= x[i] + cfg.margin_grid + safe_r.x2
                        ).OnlyEnforceIf([same_page, b_right])
                        b_top = model.NewBoolVar(f"ofbt_{i}_{j}")
                        model.Add(
                            y[j] + p2.outer_h_grid <= y[i] + cfg.margin_grid + safe_r.y
                        ).OnlyEnforceIf([same_page, b_top])
                        b_bottom = model.NewBoolVar(f"ofbb_{i}_{j}")
                        model.Add(
                            y[j] >= y[i] + cfg.margin_grid + safe_r.y2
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

        # 4. Total occlusion limit for each photo j from ALL higher-z photos i > j
        for j, p2 in enumerate(self.photos):
            relevant_areas = [ij_areas[(i, j)] for i in range(j + 1, len(self.photos))]
            if not relevant_areas:
                continue

            total_occluded = model.NewIntVar(
                0, p2.inner_w_grid * p2.inner_h_grid, f"total_occ_{j}"
            )
            model.Add(total_occluded == sum(relevant_areas))

            overlap_limit = int(
                cfg.overlap_max
                * (0.2 if p2.face_count == 0 else 1.0)
                * (p2.inner_w_grid * p2.inner_h_grid)
            )
            model.Add(total_occluded <= overlap_limit)

        # Objectives
        # 1. Minimize Page Count
        total_pages = model.NewIntVar(0, self.max_pages, "total_pages")
        model.Add(total_pages == sum(page_used))

        # 2. Maximize photo count per used page to encourage density
        photos_per_page = [
            model.NewIntVar(0, len(self.photos), f"count_{j}")
            for j in range(self.max_pages)
        ]
        for j in range(self.max_pages):
            matches = [model.NewBoolVar(f"m_{i}_{j}") for i in range(len(self.photos))]
            for i in range(len(self.photos)):
                model.Add(photo_page[i] == j).OnlyEnforceIf(matches[i])
                model.Add(photo_page[i] != j).OnlyEnforceIf(matches[i].Not())
            model.Add(photos_per_page[j] == sum(matches))

        # We maximize the sum of photos on used pages (which is just len(photos))
        # and minimize total pages.
        model.Minimize(total_pages)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = (
            5.0  # Faster iteration for troubleshooting
        )
        status = solver.Solve(model)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(
                f"CP-SAT failed to find a valid layout (status {status})"
            )

        # Group photos by assigned page index
        photos_by_page: dict[int, list[int]] = {}
        for i in range(len(self.photos)):
            p_idx = solver.Value(photo_page[i])
            photos_by_page.setdefault(p_idx, []).append(i)

        results = []
        # Sort by page index to maintain consistent output order
        for p_idx in sorted(photos_by_page.keys()):
            # Reconstruct PageState incrementally in input order (z-order)
            # This ensures occlusions are calculated correctly for lower photos
            page_state = PageState(cfg=cfg)

            # Process only photos assigned to this page, in their original list order (z-order)
            indices = sorted(photos_by_page[p_idx])
            for i in indices:
                photo = self.photos[i]
                px = solver.Value(x[i])
                py = solver.Value(y[i])

                # Use _placement_valid which checks all constraints against already placed photos
                res = _placement_valid(photo, page_state, px, py, return_reason=True)
                if isinstance(res, tuple):
                    _, reason = res
                    # Detailed debug output for reconstruction failure
                    msg = [
                        f"\nCP-SAT RECONSTRUCTION FAILURE on Page {p_idx}:",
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

            # Once all placements are added, update occlusion estimates to be final
            page_state.recalculate_occlusions()

            results.append(
                PageLayout(
                    placements=page_state.placements,
                    # Use conservative probe dimensions for future valid location checks
                    probe_w_grid=min(p.outer.w for p in page_state.placements),
                    probe_h_grid=min(p.outer.h for p in page_state.placements),
                )
            )

        return results


def plan_pages_for_photos(
    photos: list[Photo], cfg: Config, seed: int
) -> list[PageLayout]:
    if not photos:
        return []

    try:
        placer = CPSatPlacer(photos, cfg)
        return placer.solve()
    except ImportError:
        print(
            "Warning: 'ortools' not found. Falling back to greedy layout.",
            file=sys.stderr,
        )
        rng = random.Random(seed)
        meta_by_id = {p.id: p for p in photos}
        # Get conservative probe dimensions from the first batch
        pw, ph = _conservative_probe_outer_dims_from_photos(cfg, photos)
        pages = _init_pages_greedy(photos, cfg, rng, probe_w_grid=pw, probe_h_grid=ph)
        pages = _optimize_pages(pages, meta_by_id, cfg, rng)
        return [
            PageLayout(
                placements=p.placements,
                probe_w_grid=p.probe_w_grid,
                probe_h_grid=p.probe_h_grid,
            )
            for p in pages
        ]


def plan_group_task(
    args: tuple[int, list[Photo], Config, int],
) -> tuple[int, GroupLayout]:
    group_idx, photos, cfg, seed = args
    pages = plan_pages_for_photos(photos, cfg, seed=seed + group_idx * 101)
    return group_idx, GroupLayout(pages=pages)


def merge_two_groups_task(
    args: tuple[int, GroupLayout, GroupLayout, list[Photo], Config, int],
) -> tuple[int, GroupLayout]:
    """Merge left/right groups; reflow boundary pages (last2 + first2)."""
    out_idx, left, right, boundary_photos, cfg, seed = args

    left_keep = left.pages[:-2] if len(left.pages) > 2 else []
    right_keep = right.pages[2:] if len(right.pages) > 2 else []

    # Re-plan boundary photos together
    boundary_photos_sorted = _sort_photos(boundary_photos)
    new_pages = plan_pages_for_photos(
        boundary_photos_sorted, cfg, seed=seed + out_idx * 313
    )

    merged_pages = left_keep + new_pages + right_keep
    return out_idx, GroupLayout(pages=merged_pages)


def build_day_groups(metas: list[Photo], target_group_size: int) -> list[list[Photo]]:
    """Chunk photos into groups targeting target_group_size photos, keeping days atomic.

    1. If a single day contains > 2x groupsize, split it into chunks of 2x groupsize
       sorted naturally by filename.
    2. If the last group has < 1/2 groupsize, merge it into the previous group.
    """
    # Group by day first
    metas_sorted = _sort_photos(metas)
    day_buckets: list[list[Photo]] = []
    cur_day: Optional[dt.date] = None
    cur_list: list[Photo] = []
    for m in metas_sorted:
        if cur_day is None or m.day != cur_day:
            if cur_list:
                day_buckets.append(cur_list)
            cur_day = m.day
            cur_list = [m]
        else:
            cur_list.append(m)
    if cur_list:
        day_buckets.append(cur_list)

    # Explode days that are too large (> 2x groupsize)
    processed_buckets: list[list[Photo]] = []
    split_limit = 2 * target_group_size
    for bucket in day_buckets:
        if len(bucket) > split_limit:
            # Sort by tiebreak (capture_dt then path)
            bucket = _sort_photos(bucket)
            for i in range(0, len(bucket), split_limit):
                processed_buckets.append(bucket[i : i + split_limit])
        else:
            processed_buckets.append(bucket)

    groups: list[list[Photo]] = []
    current_group: list[Photo] = []

    for bucket in processed_buckets:
        current_group.extend(bucket)
        # Close the group only once we hit or exceed the target minimum
        if len(current_group) >= target_group_size:
            groups.append(current_group)
            current_group = []

    if current_group:
        # If there's a remainder and it's too small (under half minimum),
        # merge it into the previous group if one exists.
        if groups and len(current_group) < (target_group_size // 2):
            groups[-1].extend(current_group)
        else:
            groups.append(current_group)

    # Final pass: Split any group > 2x target into balanced chunks
    final_groups: list[list[Photo]] = []
    for g in groups:
        if len(g) > 2 * target_group_size:
            # Calculate how many chunks we need to get close to target_group_size
            n_chunks = max(2, int(round(len(g) / target_group_size)))
            chunk_size = len(g) // n_chunks
            remainder = len(g) % n_chunks

            idx = 0
            for i in range(n_chunks):
                # Distribute remainder across first few chunks
                size = chunk_size + (1 if i < remainder else 0)
                final_groups.append(g[idx : idx + size])
                idx += size
        else:
            final_groups.append(g)

    groups = final_groups

    # Print summary of groups
    for i, g in enumerate(groups):
        dates = sorted([m.day for m in g])
        start, end = dates[0], dates[-1]
        print(
            f"Group {i + 1}: {start} to {end} ({len(g)} photos)",
            file=sys.stderr,
        )

    return groups


def hierarchical_merge_groups(
    group_layouts: list[GroupLayout],
    meta_by_id: dict[int, Photo],
    cfg: Config,
    seed: int,
    max_workers: int,
) -> GroupLayout:
    """Merge in parallel in a binary-tree style."""

    layouts = group_layouts
    level = 0

    while len(layouts) > 1:
        tasks: list[tuple[int, GroupLayout, GroupLayout, list[Photo], Config, int]] = []
        next_layouts: list[Optional[GroupLayout]] = [None] * ((len(layouts) + 1) // 2)

        # Build merge tasks
        out_i = 0
        j = 0
        while j < len(layouts):
            left = layouts[j]
            if j + 1 >= len(layouts):
                next_layouts[out_i] = left
                out_i += 1
                break
            right = layouts[j + 1]

            # Boundary pages
            left_boundary = left.pages[-2:] if len(left.pages) >= 2 else left.pages
            right_boundary = right.pages[:2] if len(right.pages) >= 2 else right.pages
            boundary_ids: list[int] = []
            for pg in left_boundary + right_boundary:
                for pl in pg.placements:
                    boundary_ids.append(pl.photo_id)
            # Dedup while preserving order
            seen = set()
            boundary_unique: list[int] = []
            for pid in boundary_ids:
                if pid in seen:
                    continue
                seen.add(pid)
                boundary_unique.append(pid)
            boundary_photos = [
                meta_by_id[pid] for pid in boundary_unique if pid in meta_by_id
            ]

            tasks.append(
                (out_i, left, right, boundary_photos, cfg, seed + level * 10007)
            )
            out_i += 1
            j += 2

        if tasks:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(merge_two_groups_task, t) for t in tasks]
                for f in tqdm(
                    concurrent.futures.as_completed(futs),
                    total=len(futs),
                    desc=f"Merge level {level}",
                    unit="merge",
                ):
                    idx, merged = f.result()
                    next_layouts[idx] = merged

        layouts = [g for g in next_layouts if g is not None]
        level += 1

    return layouts[0]


# --------------------------- Rendering ---------------------------


def compute_render_offset(
    placement: Placement,
    actual_inner_w_px: int,
    actual_inner_h_px: int,
    page_w_grid: int,
    page_h_grid: int,
    dpi: int,
) -> tuple[int, int]:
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


def render_gpu_jpg_pages(
    pages: list[PageLayout],
    cfg: Config,
    out_dir: Path,
) -> None:
    """Render pages using pynvjpeg for hardware acceleration and CuPy for compositing."""
    import cupy as cp
    import nvjpeg
    from PIL import Image, ImageOps

    from photobook.rect import grid_to_pixels

    out_dir.mkdir(parents=True, exist_ok=True)
    nj = nvjpeg.NvJpeg()

    # When showing grid, render the full candidate area; otherwise just the page
    if cfg.show_grid:
        margin_in = cfg.off_page_margin_in
        canvas_w_in = cfg.page_w_in + 2 * margin_in
        canvas_h_in = cfg.page_h_in + 2 * margin_in
        # Offset to convert page coords to canvas coords
        offset_x_in = margin_in
        offset_y_in = margin_in
    else:
        canvas_w_in = cfg.page_w_in
        canvas_h_in = cfg.page_h_in
        offset_x_in = 0.0
        offset_y_in = 0.0

    Wpx = int(round(canvas_w_in * cfg.dpi))
    Hpx = int(round(canvas_h_in * cfg.dpi))
    offset_x_px = int(round(offset_x_in * cfg.dpi))
    offset_y_px = int(round(offset_y_in * cfg.dpi))
    pm_px = int(round(cfg.page_margin_in * cfg.dpi))

    # Physical page bounds in canvas coords (pixels)
    page_x0_px = offset_x_px
    page_y0_px = offset_y_px
    page_x1_px = page_x0_px + int(round(cfg.page_w_in * cfg.dpi))
    page_y1_px = page_y0_px + int(round(cfg.page_h_in * cfg.dpi))

    for idx, pg in enumerate(tqdm(pages, desc="Render: GPU JPG", unit="page")):
        # Initialize canvas on GPU (H, W, C)
        # Use light gray for grid mode to distinguish candidate area from page
        if cfg.show_grid:
            canvas = cp.full((Hpx, Wpx, 3), 200, dtype=cp.uint8)
            # Fill the physical page area with white
            canvas[page_y0_px:page_y1_px, page_x0_px:page_x1_px] = 255
        else:
            canvas = cp.full((Hpx, Wpx, 3), 255, dtype=cp.uint8)

        for pl in pg.placements:
            # Use actual pixel dimensions for rendering (may be smaller than grid-based)
            iw_px = (
                pl.inner_w_px
                if pl.inner_w_px > 0
                else grid_to_pixels(pl.inner.w, cfg.dpi)
            )
            ih_px = (
                pl.inner_h_px
                if pl.inner_h_px > 0
                else grid_to_pixels(pl.inner.h, cfg.dpi)
            )

            # Compute edge alignment offset
            edge_offset_x, edge_offset_y = compute_render_offset(
                pl, iw_px, ih_px, cfg.page_w_grid, cfg.page_h_grid, cfg.dpi
            )

            # Hardware-accelerated decode
            raw_bytes = Path(pl.path).read_bytes()
            img_gpu = nj.decode(raw_bytes)
            im = Image.fromarray(cp.asnumpy(img_gpu))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = im.resize((iw_px, ih_px), resample=Image.Resampling.BILINEAR)
            img_resized_gpu = cp.asarray(im)

            # Composite on GPU (convert grid coords to canvas coords, apply edge offset)
            ix = grid_to_pixels(pl.inner.x, cfg.dpi) + offset_x_px + edge_offset_x
            iy = grid_to_pixels(pl.inner.y, cfg.dpi) + offset_y_px + edge_offset_y

            # First draw white border (outer) - also apply edge offset for consistency
            ox = grid_to_pixels(pl.outer.x, cfg.dpi) + offset_x_px + edge_offset_x
            oy = grid_to_pixels(pl.outer.y, cfg.dpi) + offset_y_px + edge_offset_y
            # Use actual dimensions for outer border calculation
            margin_px = grid_to_pixels(cfg.margin_grid, cfg.dpi)
            ow = iw_px + 2 * margin_px
            oh = ih_px + 2 * margin_px

            canvas[oy : oy + oh, ox : ox + ow] = 255

            # Paste inner image, clipping if it extends beyond canvas boundaries
            y1, y2 = max(0, iy), min(Hpx, iy + ih_px)
            x1, x2 = max(0, ix), min(Wpx, ix + iw_px)

            if y2 > y1 and x2 > x1:
                # Calculate which part of the source image to use
                src_y1 = y1 - iy
                src_y2 = src_y1 + (y2 - y1)
                src_x1 = x1 - ix
                src_x2 = src_x1 + (x2 - x1)

                canvas[y1:y2, x1:x2] = img_resized_gpu[src_y1:src_y2, src_x1:src_x2]

        # Final page margins (in canvas coords)
        if pm_px > 0:
            canvas[page_y0_px : page_y0_px + pm_px, page_x0_px:page_x1_px] = 255
            canvas[page_y1_px - pm_px : page_y1_px, page_x0_px:page_x1_px] = 255
            canvas[page_y0_px:page_y1_px, page_x0_px : page_x0_px + pm_px] = 255
            canvas[page_y0_px:page_y1_px, page_x1_px - pm_px : page_x1_px] = 255

        # Draw face safe zones (40% transparency purple)
        face_fill = cp.array([128, 0, 128], dtype=cp.uint8)
        for pl in pg.placements:
            # Use actual pixel dimensions for rendering
            iw_px = (
                pl.inner_w_px
                if pl.inner_w_px > 0
                else grid_to_pixels(pl.inner.w, cfg.dpi)
            )
            ih_px = (
                pl.inner_h_px
                if pl.inner_h_px > 0
                else grid_to_pixels(pl.inner.h, cfg.dpi)
            )

            # Compute edge alignment offset
            edge_offset_x, edge_offset_y = compute_render_offset(
                pl, iw_px, ih_px, cfg.page_w_grid, cfg.page_h_grid, cfg.dpi
            )

            for fr in pl.face_safe_rects_page:
                # Apply the same edge offset to the overlays
                fx = grid_to_pixels(fr.x, cfg.dpi) + offset_x_px + edge_offset_x
                fy = grid_to_pixels(fr.y, cfg.dpi) + offset_y_px + edge_offset_y
                fw = grid_to_pixels(fr.w, cfg.dpi)
                fh = grid_to_pixels(fr.h, cfg.dpi)

                # 40% transparency: (canvas * 0.6) + (face_fill * 0.4)
                canvas[fy : fy + fh, fx : fx + fw] = (
                    (canvas[fy : fy + fh, fx : fx + fw].astype(cp.uint16) * 6)
                    + (face_fill.astype(cp.uint16) * 4)
                ) // 10

        # Draw grid overlay LAST: green squares at VALID locations and the full NxM gridlines
        if cfg.show_grid:
            g_px = grid_to_pixels(1, cfg.dpi)  # 1 grid unit in pixels

            # Reconstruct a PageState from this page's placements to compute valid locations.
            # Use the probe dimensions persisted during layout planning.
            page_state = PageState(
                cfg=cfg, probe_w_grid=pg.probe_w_grid, probe_h_grid=pg.probe_h_grid
            )
            for pl in pg.placements:
                add_placement_to_page(page_state, _placement_clone_reset(pl))

            page_state.ensure_valid_locations()

            # Colors for transparent blending
            valid_fill = cp.array([200, 255, 200], dtype=cp.uint8)
            grid_line_color = cp.array([180, 180, 180], dtype=cp.uint8)

            # 1. Draw NxM gridlines across the entire canvas at integer grid positions
            # Compute grid range in grid units
            offset_grid = cfg.off_page_margin_grid if cfg.show_grid else 0
            min_grid_x = -offset_grid
            max_grid_x = cfg.page_w_grid + offset_grid
            min_grid_y = -offset_grid
            max_grid_y = cfg.page_h_grid + offset_grid

            # Vertical lines at each integer grid x
            for gx_grid in range(min_grid_x, max_grid_x + 1):
                gx = grid_to_pixels(gx_grid, cfg.dpi) + offset_x_px
                if 0 <= gx < Wpx:
                    canvas[:, gx : gx + 1] = (canvas[:, gx : gx + 1] // 2) + (
                        grid_line_color // 2
                    )

            # Horizontal lines at each integer grid y
            for gy_grid in range(min_grid_y, max_grid_y + 1):
                gy = grid_to_pixels(gy_grid, cfg.dpi) + offset_y_px
                if 0 <= gy < Hpx:
                    canvas[gy : gy + 1, :] = (canvas[gy : gy + 1, :] // 2) + (
                        grid_line_color // 2
                    )

            # 2. Draw green squares for valid candidates (now integer tuples)
            for x_grid, y_grid in page_state.valid_locations:
                sx = grid_to_pixels(x_grid, cfg.dpi) + offset_x_px
                sy = grid_to_pixels(y_grid, cfg.dpi) + offset_y_px

                # 60% transparency: (canvas * 0.6) + (valid_fill * 0.4)
                canvas[sy : sy + g_px, sx : sx + g_px] = (
                    (canvas[sy : sy + g_px, sx : sx + g_px].astype(cp.uint16) * 6)
                    + (valid_fill.astype(cp.uint16) * 4)
                ) // 10

            # Draw physical page boundary as a thick blue rectangle (also 50% transparent)
            blue = cp.array([100, 100, 255], dtype=cp.uint8)
            border_thickness = max(2, int(round(0.02 * cfg.dpi)))

            # Define the boundary edges
            edges = [
                (
                    page_y0_px,
                    page_y0_px + border_thickness,
                    page_x0_px,
                    page_x1_px,
                ),  # Top
                (
                    page_y1_px - border_thickness,
                    page_y1_px,
                    page_x0_px,
                    page_x1_px,
                ),  # Bottom
                (
                    page_y0_px,
                    page_y1_px,
                    page_x0_px,
                    page_x0_px + border_thickness,
                ),  # Left
                (
                    page_y0_px,
                    page_y1_px,
                    page_x1_px - border_thickness,
                    page_x1_px,
                ),  # Right
            ]
            for y1, y2, x1, x2 in edges:
                canvas[y1:y2, x1:x2] = (canvas[y1:y2, x1:x2] // 2) + (blue // 2)

        # Hardware-accelerated JPG encode
        out_path = out_dir / f"page_{idx:04d}.jpg"
        page_np = cp.asnumpy(canvas)
        jpg_encoded = nj.encode(page_np)
        with open(out_path, "wb") as f:
            f.write(jpg_encoded)


def render_ascii_debug(pages: list[PageLayout], cfg: Config) -> None:
    """Print an ASCII representation of each page's grid."""
    for idx, pg in enumerate(pages):
        print(f"\n--- PAGE {idx:04d} ---")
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
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.utils import ImageReader
    from reportlab.lib.colors import white
    from PIL import Image, ImageOps

    from photobook.rect import grid_to_inches, grid_to_pixels

    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    Wpt = cfg.page_w_in * 72.0
    Hpt = cfg.page_h_in * 72.0
    pm_pt = cfg.page_margin_in * 72.0

    c = rl_canvas.Canvas(str(out_pdf), pagesize=(Wpt, Hpt))

    def _load_resized(path: str, w: int, h: int) -> Image.Image:
        with Image.open(path) as im0:
            im = ImageOps.exif_transpose(im0).convert("RGB")
            if im.size != (w, h):
                im = im.resize((w, h), resample=Image.Resampling.LANCZOS)
            return im

    for pg in tqdm(pages, desc="Render: PDF", unit="page"):
        # White page background
        c.setFillColor(white)
        c.rect(0, 0, Wpt, Hpt, stroke=0, fill=1)

        for pl in pg.placements:
            # Use actual pixel dimensions for rendering
            iw_px = (
                pl.inner_w_px
                if pl.inner_w_px > 0
                else grid_to_pixels(pl.inner.w, cfg.dpi)
            )
            ih_px = (
                pl.inner_h_px
                if pl.inner_h_px > 0
                else grid_to_pixels(pl.inner.h, cfg.dpi)
            )

            # Compute edge alignment offset (in pixels, then convert to points)
            edge_offset_x_px, edge_offset_y_px = compute_render_offset(
                pl, iw_px, ih_px, cfg.page_w_grid, cfg.page_h_grid, cfg.dpi
            )
            edge_offset_x_pt = (edge_offset_x_px / cfg.dpi) * 72.0
            edge_offset_y_pt = (edge_offset_y_px / cfg.dpi) * 72.0

            # Actual inner dimensions in inches and points
            inner_w_in_actual = iw_px / cfg.dpi
            inner_h_in_actual = ih_px / cfg.dpi
            iw_pt = inner_w_in_actual * 72.0
            ih_pt = inner_h_in_actual * 72.0

            # Grid-based positions in inches
            inner_x_in = grid_to_inches(pl.inner.x)
            inner_y_in = grid_to_inches(pl.inner.y)

            # Outer border uses actual dimensions plus margin
            margin_in = cfg.margin_in
            outer_w_in_actual = inner_w_in_actual + 2 * margin_in
            outer_h_in_actual = inner_h_in_actual + 2 * margin_in
            outer_x_in = inner_x_in - margin_in
            outer_y_in = inner_y_in - margin_in

            # Apply edge offset to positions
            ox_pt = (outer_x_in * 72.0) + edge_offset_x_pt
            # PDF y-coordinate is from bottom, so edge_offset_y shifts differently
            oy_pt = (
                cfg.page_h_in - (outer_y_in + outer_h_in_actual)
            ) * 72.0 - edge_offset_y_pt
            ow_pt = outer_w_in_actual * 72.0
            oh_pt = outer_h_in_actual * 72.0
            c.setFillColor(white)
            c.rect(ox_pt, oy_pt, ow_pt, oh_pt, stroke=0, fill=1)

            # Image position with edge offset
            ix_pt = (inner_x_in * 72.0) + edge_offset_x_pt
            iy_pt = (
                cfg.page_h_in - (inner_y_in + inner_h_in_actual)
            ) * 72.0 - edge_offset_y_pt

            im = _load_resized(pl.path, iw_px, ih_px)
            c.drawImage(
                ImageReader(im), ix_pt, iy_pt, width=iw_pt, height=ih_pt, mask="auto"
            )

        if pm_pt > 0:
            c.setFillColor(white)
            c.rect(0, 0, Wpt, pm_pt, stroke=0, fill=1)
            c.rect(0, Hpt - pm_pt, Wpt, pm_pt, stroke=0, fill=1)
            c.rect(0, 0, pm_pt, Hpt, stroke=0, fill=1)
            c.rect(Wpt - pm_pt, 0, pm_pt, Hpt, stroke=0, fill=1)

        c.showPage()

    c.save()


# --------------------------- Layout serialization (optional) ---------------------------


def layout_to_json(pages: list[PageLayout], cfg: Config) -> dict[str, Any]:
    from photobook.rect import grid_to_inches, GRID_INCHES

    def rect_grid(r: GridRect) -> dict[str, int]:
        """Return grid coordinates as integers."""
        return {
            "x": r.x,
            "y": r.y,
            "w": r.w,
            "h": r.h,
        }

    def rect_inches(r: GridRect) -> dict[str, float]:
        """Return coordinates converted to inches."""
        return {
            "x": grid_to_inches(r.x),
            "y": grid_to_inches(r.y),
            "w": grid_to_inches(r.w),
            "h": grid_to_inches(r.h),
        }

    return {
        "grid_inches": GRID_INCHES,
        "page_w_in": cfg.page_w_in,
        "page_h_in": cfg.page_h_in,
        "page_w_grid": cfg.page_w_grid,
        "page_h_grid": cfg.page_h_grid,
        "dpi": cfg.dpi,
        "margin_in": cfg.margin_in,
        "margin_grid": cfg.margin_grid,
        "face_safe_in": cfg.face_safe_in,
        "overlap_max": cfg.overlap_max,
        "scale": cfg.scale,
        "pages": [
            {
                "placements": [
                    {
                        "photo_id": pl.photo_id,
                        "path": pl.path,
                        "outer_grid": rect_grid(pl.outer),
                        "inner_grid": rect_grid(pl.inner),
                        "outer_in": rect_inches(pl.outer),
                        "inner_in": rect_inches(pl.inner),
                        "inner_px": {"w": pl.inner_w_px, "h": pl.inner_h_px},
                        "faces_grid": [rect_grid(fr) for fr in pl.face_rects_page],
                        "faces_in": [rect_inches(fr) for fr in pl.face_rects_page],
                    }
                    for pl in pg.placements
                ]
            }
            for pg in pages
        ],
    }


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
        "--groupsize",
        type=int,
        default=30,
        help="Target number of photos per planning group; days are kept together (default: 30)",
    )
    p.add_argument(
        "--groups",
        type=str,
        default=None,
        help="Comma-separated list of group indices to process (e.g. '0,1,5'). If omitted, all groups are processed.",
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
        "--ctx-id", type=int, default=0, help="InsightFace ctx_id (GPU id), default 0"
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
        "--debug-overlay",
        action="store_true",
        help="Draw face/safe boxes on PNG output",
    )
    p.add_argument(
        "--grid",
        action="store_true",
        help="Show the layout candidate grid (green squares) on output pages",
    )
    p.add_argument(
        "--debug",
        action="store_false",
        dest="debug",
        default=True,
        help="Print an ASCII representation of the grid instead of rendering files (default: True)",
    )
    p.add_argument(
        "--skip-merge",
        action="store_true",
        help="Skip hierarchical merging/reflowing of group boundaries",
    )
    p.add_argument(
        "--layout-json", type=str, default=None, help="Write layout JSON to this path"
    )

    p.add_argument(
        "--print-requirements",
        action="store_true",
        help="Print dependency names (no versions) and exit",
    )

    return p.parse_args(argv)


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

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}", file=sys.stderr)
        return 2

    paths = discover_images(input_dir)
    if not paths:
        print("No supported images found.", file=sys.stderr)
        return 1

    # Project-specific cache based on the absolute output directory path
    cfg.show_grid = args.grid
    cfg.debug_ascii = args.debug

    # Create a readable key by replacing filesystem-unfriendly chars with underscores
    abs_out = str(out_dir.resolve())
    project_key = "".join([c if c.isalnum() else "_" for c in abs_out]).strip("_")
    cache_base = Path("~/.cache/photobook").expanduser() / project_key
    cache_base.mkdir(parents=True, exist_ok=True)

    meta_cache_path = cache_base / "meta.json"
    cv_cache_path = cache_base / "cv.json"

    meta_cache, meta_mtime = load_cache(meta_cache_path)
    cv_cache, cv_mtime = load_cache(cv_cache_path)

    metas = Photo.read_photos(
        paths, max_workers=int(args.threads), cache=meta_cache, cache_mtime=meta_mtime
    )

    # Face detection (and also determine oriented sizes)
    if args.faces == "insightface":
        import nvjpeg
        import logging
        import io
        from contextlib import redirect_stdout, redirect_stderr

        # Suppress InsightFace and ONNX Runtime initialization logs
        logging.getLogger("insightface").setLevel(logging.ERROR)
        logging.getLogger("onnxruntime").setLevel(logging.ERROR)

        # Redirect stdout/stderr during initialization to suppress C++ level prints
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )

        nj = nvjpeg.NvJpeg()
        det_size_valid = (int(args.det_size) // 32) * 32
        app.prepare(
            ctx_id=int(args.ctx_id),
            det_thresh=float(args.det_thresh),
            det_size=(det_size_valid, det_size_valid),
        )

        records = cv_cache.setdefault("records", {})
        for m in tqdm(metas, desc="Faces: detect", unit="img"):
            m.detect_faces(app, nj, records, cv_mtime)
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

    # Build day groups
    groups = build_day_groups(metas, target_group_size=int(args.groupsize))

    # Optional group filtering
    if args.groups:
        requested_indices = {int(x.strip()) for x in args.groups.split(",")}
        groups = [g for i, g in enumerate(groups) if i in requested_indices]
        if not groups:
            print(
                f"Error: No groups matched the filter: {args.groups}",
                file=sys.stderr,
            )
            return 1
        print(f"Filtering to groups: {sorted(requested_indices)}", file=sys.stderr)

    # Plan each group in processes
    planned: list[Optional[GroupLayout]] = [None] * len(groups)
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.processes)) as ex:
        futs = [
            ex.submit(plan_group_task, (i, groups[i], cfg, int(args.seed)))
            for i in range(len(groups))
        ]
        for f in tqdm(
            concurrent.futures.as_completed(futs),
            total=len(futs),
            desc="Plan groups",
            unit="group",
        ):
            idx, gl = f.result()
            planned[idx] = gl

    group_layouts = [g for g in planned if g is not None]
    if not group_layouts:
        print("No pages produced.", file=sys.stderr)
        return 1

    meta_by_id = {m.id: m for m in metas}

    if args.skip_merge or args.groups:
        # If we filtered groups, merging across non-contiguous gaps isn't supported/intended.
        pages = []
        for gl in group_layouts:
            pages.extend(gl.pages)

        # Print final group-level stats for the combined filtered result
        pstates = [
            _rebuild_page_from_placements(
                cfg, pg.placements, pg.probe_w_grid, pg.probe_h_grid
            )
            for pg in pages
        ]

        all_placements = [pl for pg in pages for pl in pg.placements]
        edge_stats = [p.edge_stats() for p in pstates]
        med_cov = 0.0
        min_cov = 0.0
        if edge_stats:
            import statistics

            means = [s["mean"] for s in edge_stats]
            med_cov = statistics.median(means)
            min_cov = min(means)

        area_stats = [p.coverage_frac() for p in pstates]
        import statistics

        med_area = statistics.median(area_stats) if area_stats else 0.0
        min_area = min(area_stats) if area_stats else 0.0

        print(
            f"Filtered result summary: Pages={len(pages)}, Photos={len(all_placements)}/{len(metas)}, "
            f"{med_area * 100:.0f}%/{min_area * 100:.0f}% median/min area covered, "
            f"{med_cov * 100:.0f}%/{min_cov * 100:.0f}% median/min edge covered",
            file=sys.stderr,
        )
    else:
        # Merge hierarchically
        merged = hierarchical_merge_groups(
            group_layouts,
            meta_by_id=meta_by_id,
            cfg=cfg,
            seed=int(args.seed),
            max_workers=int(args.processes),
        )
        pages = merged.pages

    # Optional layout JSON
    if args.layout_json:
        Path(args.layout_json).write_text(
            json.dumps(layout_to_json(pages, cfg), indent=2), "utf-8"
        )

    # Render
    if cfg.debug_ascii:
        render_ascii_debug(pages, cfg)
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
