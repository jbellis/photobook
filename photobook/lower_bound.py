#!/usr/bin/env python3
"""Fast lower-bound page planner with a Rust protected-core packer."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

LIB_BASENAME = "libphotobook_lower_bound"


@dataclass
class LowerBoundPage:
    """Placement set from a single fast solver attempt."""

    placements: list[Any]
    selected_ids: set[int]
    score: int


def _estimate_score(placements: list[Any]) -> int:
    return sum(p.inner_area for p in placements)


def _placement_valid_lower_bound(
    photo: Any, page_state: Any, x: int, y: int, return_reason: bool = False
) -> Any | tuple[None, str]:
    from photobook.collage import _placement_valid

    return _placement_valid(
        photo,
        page_state,
        x,
        y,
        return_reason=return_reason,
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
def _solve_page_rust() -> Any:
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
        raise RuntimeError(f"Failed to load Rust lower-bound module from {lib_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[misc]
    if not hasattr(module, "solve_page"):
        raise RuntimeError(
            f"Rust lower-bound module at {lib_path} is stale and does not export "
            f"solve_page.\nRebuild it with: cargo build --manifest-path {manifest} --release"
        )
    return module.solve_page


def _pack_one_page(
    ordered_photos: list[Any],
    cfg: Any,
    *,
    required_photo_ids: set[int] | None = None,
) -> LowerBoundPage:
    from photobook.collage import (
        PageState,
        _protected_rect_for_photo,
        add_placement_to_page,
    )

    page_state = PageState(cfg=cfg)
    live = page_state.live_rect()
    if not ordered_photos:
        return LowerBoundPage([], set(), 0)

    solve_page = _solve_page_rust()
    required_ids = set(required_photo_ids or set())

    photo_specs = []
    photo_by_id: dict[int, Any] = {}
    for photo in ordered_photos:
        if photo.inner_w_grid <= 0 or photo.inner_h_grid <= 0:
            continue

        protected = _protected_rect_for_photo(photo, cfg, 0, 0)
        photo_specs.append(
            (
                photo.id,
                photo.inner_w_grid,
                photo.inner_h_grid,
                protected.x,
                protected.y,
                protected.w,
                protected.h,
                photo.inner_w_grid * photo.inner_h_grid,
                photo.id in required_ids,
            )
        )
        photo_by_id[photo.id] = photo

    missing_required = required_ids.difference(photo_by_id)
    if missing_required:
        raise RuntimeError(
            f"Required photos are missing from solver input: {sorted(missing_required)}"
        )

    placed = []
    selected_ids = set[int]()
    time_limit_ms = max(25, int(round(max(0.0, float(cfg.page_time)) * 1000.0)))

    for photo_id, inner_x, inner_y in solve_page(
        live.w,
        live.h,
        photo_specs,
        time_limit_ms,
    ):
        photo = photo_by_id[photo_id]
        candidate = _placement_valid_lower_bound(
            photo,
            page_state,
            inner_x + live.x,
            inner_y + live.y,
            return_reason=True,
        )
        if isinstance(candidate, tuple):
            _, reason = candidate
            raise RuntimeError(
                f"Rust lower-bound solver returned an invalid placement for "
                f"photo_id={photo_id}: {reason}"
            )
        add_placement_to_page(page_state, candidate)
        placed.append(candidate)
        selected_ids.add(photo_id)

    if required_ids and not required_ids.issubset(selected_ids):
        return LowerBoundPage([], set(), 0)

    return LowerBoundPage(placed, selected_ids, _estimate_score(placed))


def solve_lower_bound_page(
    photos: list[Any],
    cfg: Any,
    *,
    required_photo_ids: set[int] | None = None,
) -> LowerBoundPage:
    if not photos:
        return LowerBoundPage([], set(), 0)
    return _pack_one_page(
        list(photos),
        cfg,
        required_photo_ids=required_photo_ids,
    )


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
