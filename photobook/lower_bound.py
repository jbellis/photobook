#!/usr/bin/env python3
"""Fast lower-bound page planner with a Rust no-overlap rectangle packer."""

from __future__ import annotations

import importlib.util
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


def _placement_valid_lower_bound(
    photo: Any, page_state: Any, x: int, y: int, return_reason: bool = False
) -> Any | tuple[None, str]:
    from photobook.collage import Placement

    live = page_state.live_rect()
    outer = GridRect(x, y, photo.outer_w_grid, photo.outer_h_grid)
    inner = GridRect(x, y, photo.inner_w_grid, photo.inner_h_grid)

    def fail(message: str):
        return (None, message) if return_reason else None

    if not outer.contained_in(live):
        return fail(f"Outer {outer} is outside live area {live}")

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
    photo_specs = [
        (photo.id, photo.outer_w_grid, photo.outer_h_grid)
        for photo in ordered_photos
        if photo.outer_w_grid > 0 and photo.outer_h_grid > 0
    ]
    placed = []
    selected_ids = set[int]()

    photo_by_id = {photo.id: photo for photo in ordered_photos}
    for photo_id, x, y, _, _ in pack_no_overlap(live.w, live.h, photo_specs):
        photo = photo_by_id[photo_id]
        candidate = _placement_valid_lower_bound(
            photo,
            page_state,
            x + live.x,
            y + live.y,
            return_reason=True,
        )
        if isinstance(candidate, tuple):
            continue
        add_placement_to_page(page_state, candidate)
        placed.append(candidate)
        selected_ids.add(photo_id)

    return LowerBoundPage(placed, selected_ids, _estimate_score(placed))


def solve_lower_bound_page(
    photos: list[Any],
    cfg: Any,
) -> LowerBoundPage:
    if not photos:
        return LowerBoundPage([], set(), 0)
    return _pack_one_page(list(photos), cfg)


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
