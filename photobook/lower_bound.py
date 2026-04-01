#!/usr/bin/env python3
"""Fast lower-bound page planner with a Rust no-overlap rectangle packer."""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from photobook.rect import GridRect


LIB_BASENAME = "libphotobook_lower_bound"


@dataclass
class LowerBoundPage:
    """Placement set from a single fast solver attempt."""

    placements: list[Any]
    selected_ids: set[int]
    score: int


def _estimate_score(placements: list[Any]) -> int:
    return sum(p.inner_area - p.occluded_area_est for p in placements)


def _crop_cells_for_lower_bound_side(span: int, overlap_fraction: float) -> int:
    if span <= 0:
        raise ValueError(f"span must be positive, got {span}")
    if overlap_fraction < 0.0 or overlap_fraction > 1.0:
        raise ValueError(
            f"overlap_fraction must be between 0.0 and 1.0, got {overlap_fraction}"
        )

    side_fraction = (1.0 - math.sqrt(1.0 - overlap_fraction)) / 2.0
    crop = int(math.floor(span * side_fraction))
    if crop * 2 >= span:
        return (span - 1) // 2
    return crop


def _visible_bbox_for_lower_bound(photo: Any, cfg: Any) -> GridRect:
    crop_x = _crop_cells_for_lower_bound_side(photo.inner_w_grid, cfg.overlap_max)
    crop_y = _crop_cells_for_lower_bound_side(photo.inner_h_grid, cfg.overlap_max)

    left = crop_x
    top = crop_y
    right = photo.inner_w_grid - crop_x
    bottom = photo.inner_h_grid - crop_y

    for face in photo.face_rects_grid:
        safe = face.expanded(cfg.face_safe_grid)
        left = min(left, safe.x)
        top = min(top, safe.y)
        right = max(right, safe.x2)
        bottom = max(bottom, safe.y2)

    return GridRect(left, top, right - left, bottom - top)


def _reconstruct_outer_origin_from_packed_bbox(
    photo: Any,
    live: GridRect,
    packed_bbox: GridRect,
    packed_x: int,
    packed_y: int,
) -> tuple[int, int]:
    outer_x = packed_x - packed_bbox.x + live.x
    outer_y = packed_y - packed_bbox.y + live.y
    return outer_x, outer_y


def _candidate_origins_near_packed_bbox(
    photo: Any,
    page_state: Any,
    packed_bbox: GridRect,
    packed_x: int,
    packed_y: int,
) -> list[tuple[int, int]]:
    live = page_state.live_rect()
    raw_x, raw_y = _reconstruct_outer_origin_from_packed_bbox(
        photo,
        live,
        packed_bbox,
        packed_x,
        packed_y,
    )

    xs = {
        raw_x,
        live.x - photo.outer_w_grid,
        live.x,
        live.x2 - photo.outer_w_grid,
    }
    ys = {
        raw_y,
        live.y - photo.outer_h_grid,
        live.y,
        live.y2 - photo.outer_h_grid,
    }

    for placed in page_state.placements:
        xs.update(
            {
                placed.outer.x - photo.outer_w_grid,
                placed.outer.x,
                placed.outer.x2 - photo.outer_w_grid,
                placed.outer.x2,
            }
        )
        ys.update(
            {
                placed.outer.y - photo.outer_h_grid,
                placed.outer.y,
                placed.outer.y2 - photo.outer_h_grid,
                placed.outer.y2,
            }
        )

    ordered_xs = sorted(xs, key=lambda value: (abs(value - raw_x), value))
    ordered_ys = sorted(ys, key=lambda value: (abs(value - raw_y), value))

    seen: set[tuple[int, int]] = set()
    candidates: list[tuple[int, int]] = []

    def add(x: int, y: int) -> None:
        candidate = (x, y)
        if candidate in seen:
            return
        seen.add(candidate)
        candidates.append(candidate)

    add(raw_x, raw_y)
    for x in ordered_xs:
        add(x, raw_y)
    for y in ordered_ys:
        add(raw_x, y)
    for x in ordered_xs[:8]:
        for y in ordered_ys[:8]:
            add(x, y)

    return candidates


def _placement_valid_lower_bound(
    photo: Any, page_state: Any, x: int, y: int, return_reason: bool = False
) -> Any | tuple[None, str]:
    from photobook.collage import Placement

    live = page_state.live_rect()
    page_bounds = page_state.page_rect()
    outer = GridRect(x, y, photo.outer_w_grid, photo.outer_h_grid)
    inner = GridRect(x, y, photo.inner_w_grid, photo.inner_h_grid)

    def fail(message: str):
        return (None, message) if return_reason else None

    if inner.intersection_area(live) <= 0:
        return fail(f"Inner {inner} does not intersect live area {live}")

    overlap_allowed = page_state.cfg.overlap_max
    if photo.face_count == 0:
        overlap_allowed *= 0.2

    visible_inner = inner.intersection_area(live)
    min_visible = int((1.0 - overlap_allowed) * inner.area)
    if visible_inner < min_visible:
        return fail(
            f"Insufficient visibility (cropped by page): {visible_inner} grid units visible, "
            f"minimum required {min_visible} (allowed overlap {overlap_allowed:.1%})"
        )

    for placed in page_state.placements:
        if outer.intersects(placed.outer):
            return fail(f"Outer {outer} overlaps existing placement outer {placed.outer}")

    face_rects_page = [
        GridRect(inner.x + fr.x, inner.y + fr.y, fr.w, fr.h)
        for fr in photo.face_rects_grid
    ]
    face_safe_rects_page = [
        fr.expanded(page_state.cfg.face_safe_grid) for fr in face_rects_page
    ]
    for i_f, safe in enumerate(face_safe_rects_page):
        if not safe.contained_in(page_bounds):
            return fail(
                f"Face {i_f} safe zone {safe} extends beyond page bounds {page_bounds}"
            )

    return Placement(
        photo_id=photo.id,
        path=photo.path,
        face_count=photo.face_count,
        outer=outer,
        inner=inner,
        face_rects_page=face_rects_page,
        face_safe_rects_page=face_safe_rects_page,
        inner_area=inner.area,
        occluded_area_est=0,
        inner_w_px=photo.inner_w_px,
        inner_h_px=photo.inner_h_px,
    )


def _rust_extension_paths() -> tuple[Path, Path]:
    package_root = Path(__file__).resolve().parent
    crate_root = package_root / "rust_lower_bound"
    manifest = crate_root / "Cargo.toml"
    if sys.platform.startswith("win"):
        filename = f"{LIB_BASENAME}.dll"
    elif sys.platform == "darwin":
        filename = f"{LIB_BASENAME}.dylib"
    else:
        filename = f"{LIB_BASENAME}.so"
    lib_path = crate_root / "target" / "release" / filename
    return lib_path, manifest


@lru_cache(maxsize=1)
def _pack_no_overlap_rust() -> Any:
    lib_path, manifest = _rust_extension_paths()
    if not lib_path.exists():
        raise RuntimeError(
            f"Rust lower-bound extension not built at {lib_path}.\n"
            f"Build it once with: cargo build --manifest-path {manifest} --release"
        )

    spec = importlib.util.spec_from_file_location(
        "photobook_lower_bound", str(lib_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Failed to load Rust lower-bound module from {lib_path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[misc]
    return module.pack_no_overlap


def _pack_one_page(ordered_photos: list[Any], cfg: Any) -> LowerBoundPage:
    from photobook.collage import PageState, add_placement_to_page

    page_state = PageState(cfg=cfg)
    live = page_state.live_rect()
    if not ordered_photos:
        return LowerBoundPage([], set(), 0)

    pack_no_overlap = _pack_no_overlap_rust()
    photo_specs = []
    packed_bbox_by_id: dict[int, GridRect] = {}
    for photo in ordered_photos:
        if photo.outer_w_grid <= 0 or photo.outer_h_grid <= 0:
            continue
        packed_bbox = _visible_bbox_for_lower_bound(photo, cfg)
        photo_specs.append((photo.id, packed_bbox.w, packed_bbox.h))
        packed_bbox_by_id[photo.id] = packed_bbox
    placed = []
    selected_ids = set[int]()

    photo_by_id = {photo.id: photo for photo in ordered_photos}
    for photo_id, x, y, _, _ in pack_no_overlap(live.w, live.h, photo_specs):
        photo = photo_by_id[photo_id]
        packed_bbox = packed_bbox_by_id[photo_id]
        candidate = None
        for outer_x, outer_y in _candidate_origins_near_packed_bbox(
            photo,
            page_state,
            packed_bbox,
            x,
            y,
        ):
            attempted = _placement_valid_lower_bound(
                photo,
                page_state,
                outer_x,
                outer_y,
                return_reason=True,
            )
            if isinstance(attempted, tuple):
                continue
            candidate = attempted
            break
        if candidate is None:
            continue
        add_placement_to_page(page_state, candidate)
        placed.append(candidate)
        selected_ids.add(photo_id)

    return LowerBoundPage(placed, selected_ids, _estimate_score(placed))


def _pack_one_page_grid_exact(
    ordered_photos: list[Any],
    cfg: Any,
    *,
    align_right: bool = False,
) -> LowerBoundPage:
    from photobook.collage import PageState, add_placement_to_page

    page_state = PageState(cfg=cfg)
    live = page_state.live_rect()
    if not ordered_photos:
        return LowerBoundPage([], set(), 0)

    pack_no_overlap = _pack_no_overlap_rust()
    photo_specs = []
    for photo in ordered_photos:
        if (
            photo.outer_w_grid <= 0
            or photo.outer_h_grid <= 0
            or photo.outer_w_grid > live.w
            or photo.outer_h_grid > live.h
        ):
            continue
        photo_specs.append((photo.id, photo.outer_w_grid, photo.outer_h_grid))

    placed = []
    selected_ids = set[int]()
    photo_by_id = {photo.id: photo for photo in ordered_photos}
    for photo_id, packed_x, packed_y, packed_w, _ in pack_no_overlap(
        live.w, live.h, photo_specs
    ):
        if align_right:
            packed_x = live.w - packed_x - packed_w
        photo = photo_by_id[photo_id]
        attempted = _placement_valid_lower_bound(
            photo,
            page_state,
            live.x + packed_x,
            live.y + packed_y,
            return_reason=True,
        )
        if isinstance(attempted, tuple):
            continue
        add_placement_to_page(page_state, attempted)
        placed.append(attempted)
        selected_ids.add(photo_id)

    return LowerBoundPage(placed, selected_ids, _estimate_score(placed))


def solve_lower_bound_page(
    photos: list[Any],
    cfg: Any,
) -> LowerBoundPage:
    if not photos:
        return LowerBoundPage([], set(), 0)
    return _pack_one_page(list(photos), cfg)


def solve_last_page_no_overlap(
    photos: list[Any],
    cfg: Any,
    *,
    align_right: bool = False,
) -> LowerBoundPage:
    if not photos:
        return LowerBoundPage([], set(), 0)
    return _pack_one_page_grid_exact(list(photos), cfg, align_right=align_right)


def solve_pages_lower_bound(
    photos: list[Any],
    cfg: Any,
    *,
    max_pages: int | None = None,
    on_committed_page: Any | None = None,
    page_index_offset: int = 0,
) -> list[Any]:
    """Run the fast lower-bound planner across all photos page-by-page."""
    from photobook.collage import PageLayout

    remaining: list[Any] = list(photos)
    pages: list[Any] = []

    if max_pages is not None and max_pages <= 0:
        return pages

    while remaining and (max_pages is None or len(pages) < max_pages):
        result = solve_lower_bound_page(
            remaining,
            cfg,
        )
        if not result.placements:
            break

        page_layout = PageLayout(result.placements)
        pages.append(page_layout)
        if on_committed_page is not None:
            on_committed_page(page_layout, page_index_offset + len(pages) - 1)
        selected_ids = result.selected_ids
        remaining = [photo for photo in remaining if photo.id not in selected_ids]
        if not selected_ids:
            break

    return pages
