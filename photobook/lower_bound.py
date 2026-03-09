#!/usr/bin/env python3
"""Fast lower-bound page planner with row-aware horizontal overlap.

The goal of this module is speed-first layout with strict validity against
existing placement constraints. It is used for baseline-estimation and for the new
`--lower-bound` CLI mode which intentionally skips CP-SAT solving.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from random import Random
from typing import Any, Callable

from photobook.rect import GridRect


@dataclass
class LowerBoundPage:
    """Placement set from a single fast solver attempt."""

    placements: list[Any]
    selected_ids: set[int]
    all_required_placed: bool
    score: int


def _ordered_photos(
    photos: list[Any], order: str, seed: int
) -> list[Any]:
    ordered = list(photos)
    if order == "natural":
        return ordered
    if order == "asc_area":
        ordered.sort(key=lambda p: (p.outer_w_grid * p.outer_h_grid, p.id))
        return ordered
    if order == "desc_area":
        ordered.sort(key=lambda p: (-(p.outer_w_grid * p.outer_h_grid), p.id))
        return ordered
    if order == "wide_first":
        ordered.sort(key=lambda p: (-(p.outer_w_grid), p.outer_h_grid, p.id))
        return ordered
    if order == "narrow_first":
        ordered.sort(key=lambda p: (p.outer_w_grid, -p.outer_h_grid, p.id))
        return ordered
    if order == "random":
        rng = Random(seed)
        rng.shuffle(ordered)
        return ordered

    # Fallback for unknown strategy names.
    return ordered


def _estimate_score(placements: list[Any]) -> int:
    return sum(p.inner_area - p.occluded_area_est for p in placements)


def _placement_valid_lower_bound(
    photo: Any, page_state: Any, x: int, y: int, return_reason: bool = False
) -> Any | tuple[None, str]:
    from photobook.collage import _placement_valid

    originals = []
    if photo.face_count == 0:
        originals.append((photo, "face_count", photo.face_count))
        photo.face_count = 1

    for pl in page_state.placements:
        if pl.face_count == 0:
            originals.append((pl, "face_count", pl.face_count))
            pl.face_count = 1

    try:
        return _placement_valid(photo, page_state, x, y, return_reason=return_reason)
    finally:
        for obj, attr, value in originals:
            setattr(obj, attr, value)


def _first_photo_failure_debug(photo: Any, page_state: Any, cfg: Any) -> str:
    """Gather exhaustive diagnostics when the first photo cannot be placed."""
    live = page_state.live_rect()
    candidate = page_state.candidate_rect()

    x_min = candidate.x
    x_max = candidate.x2 - photo.outer_w_grid
    y_min = candidate.y
    y_max = candidate.y2 - photo.outer_h_grid

    header = [
        "lower-bound first-photo placement diagnostics",
        f"photo_id={photo.id}",
        f"path={photo.path}",
        f"capture_dt={photo.capture_dt.isoformat()} day={photo.day}",
        f"face_count={photo.face_count}",
        (
            "outer_grid="
            f"{photo.outer_w_grid}x{photo.outer_h_grid} "
            f"inner_grid={photo.inner_w_grid}x{photo.inner_h_grid}"
        ),
        f"pixel_size={photo.w_px}x{photo.h_px}",
        (
            "cfg="
            f"page={cfg.page_w_grid}x{cfg.page_h_grid} "
            f"live={live} candidate={candidate} "
            f"overlap_max={cfg.overlap_max:.3f} "
            f"face_safe_grid={cfg.face_safe_grid} "
            f"page_margin_grid={cfg.page_margin_grid}"
        ),
        f"search_ranges=x[{x_min},{x_max}] y[{y_min},{y_max}]",
    ]

    if x_min > x_max or y_min > y_max:
        header.append("candidate range is empty for this photo size")
        return "\n".join(header)

    reason_counts: Counter[str] = Counter()
    reason_examples: dict[str, tuple[int, int]] = {}
    valid_examples: list[tuple[int, int]] = []
    valid_count = 0
    checked = 0

    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            checked += 1
            result = _placement_valid_lower_bound(
                photo,
                page_state,
                x,
                y,
                return_reason=True,
            )
            if isinstance(result, tuple):
                _, reason = result
                reason_counts[reason] += 1
                if reason not in reason_examples:
                    reason_examples[reason] = (x, y)
            else:
                valid_count += 1
                if len(valid_examples) < 10:
                    valid_examples.append((x, y))

    header.append(f"positions_checked={checked} valid_positions={valid_count}")
    if valid_examples:
        header.append(
            "found valid placements but heuristic did not place first photo; "
            f"sample_valid_positions={valid_examples}"
        )
        return "\n".join(header)

    header.append("no valid placements found; top failure reasons:")
    for reason, count in reason_counts.most_common(10):
        ex_x, ex_y = reason_examples[reason]
        header.append(f"- {count}x at ({ex_x},{ex_y}): {reason}")
    return "\n".join(header)


def _try_place_with_previous(
    photo: Any, prev: Any, page_state: Any, cfg: Any, row_y: int
) -> Any:
    """Place a photo with h-overlap guided by a previous photo.

    Returns the first/ best placement candidate that satisfies constraints,
    preferring the one with maximum overlap against the previous photo's inner area.
    """
    live = page_state.live_rect()
    prev_inner = prev.inner
    best_candidate = None
    best_score = (-1, -1)

    candidate_ys = {row_y + dy for dy in range(-1, 2)}
    candidate_ys.update({prev.outer.y + dy for dy in range(-1, 2)})

    x_min = prev.outer.x2 - photo.outer_w_grid
    x_max = prev.outer.x2

    if x_min < live.x:
        x_min = live.x
    if x_max > live.x2 - photo.outer_w_grid:
        x_max = live.x2 - photo.outer_w_grid
    if x_min > x_max:
        return None

    for x in range(x_max, x_min - 1, -1):

        for y in candidate_ys:
            if y < live.y or y + photo.outer_h_grid > live.y2:
                continue
            candidate = _placement_valid_lower_bound(
                photo, page_state, x, y, return_reason=True
            )
            if isinstance(candidate, tuple):
                continue
            overlap = candidate.inner.intersection_area(prev_inner)
            visible = candidate.inner.intersection_area(live)
            score = (overlap, visible)
            if score > best_score:
                best_candidate = candidate
                best_score = score

    return best_candidate


def _try_place_row_start(
    photo: Any,
    y: int,
    page_state: Any,
    cfg: Any,
    *,
    overlap_budget: int = 0,
    anchor_row: list[Any] | None = None,
) -> Any:
    """Place the first photo in a row with y options near a row boundary."""

    live = page_state.live_rect()
    x_min = live.x
    x_max = live.x2 - photo.outer_w_grid
    if photo.outer_w_grid > live.w or x_max < x_min:
        return None
    if y < live.y:
        return None
    if y + photo.outer_h_grid > live.y2:
        return None

    best_candidate = None
    best_score = (-1, -1)

    for cand_y in (
        y_val
        for y_val in range(y - overlap_budget, y + overlap_budget + 1)
        if live.y <= y_val <= live.y2 - photo.outer_h_grid
    ):
        for x in range(x_min, x_max + 1):
            candidate = _placement_valid_lower_bound(
                photo, page_state, x, cand_y, return_reason=True
            )
            if isinstance(candidate, tuple):
                continue
            overlap = 0
            if anchor_row:
                overlap = max(
                    candidate.inner.intersection_area(pl.inner) for pl in anchor_row
                )
                has_overlap = overlap > 0
            else:
                has_overlap = True
            visible = candidate.inner.intersection_area(live)
            score = (has_overlap, -candidate.outer.x, visible)
            if score > best_score:
                best_candidate = candidate
                best_score = score

    return best_candidate


def _try_place_row_start_scan_downward(
    photo: Any,
    start_y: int,
    page_state: Any,
    cfg: Any,
    *,
    anchor_row: list[Any] | None = None,
) -> Any:
    """Scan row starts downward until a valid row-start placement is found."""

    live = page_state.live_rect()
    max_y = live.y2 - photo.outer_h_grid
    row_y = max(start_y, live.y)
    if row_y > max_y:
        return None

    for cand_row_y in range(row_y, max_y + 1):
        candidate = _try_place_row_start(
            photo,
            cand_row_y,
            page_state,
            cfg,
            overlap_budget=0,
            anchor_row=anchor_row,
        )
        if candidate is not None:
            return candidate
    return None


def _pack_one_page_with_order(
    ordered_photos: list[Any],
    cfg: Any,
    seed: int,
    required_ids: frozenset[int],
    force_ids: frozenset[int],
) -> LowerBoundPage:
    """Build a single page quickly for a fixed photo ordering."""
    from photobook.collage import PageState, add_placement_to_page

    required = set(required_ids)
    required.update(force_ids)
    page_state = PageState(cfg=cfg)
    placed: list[Any] = []
    selected_ids: set[int] = set()
    current_row: list[Any] = []
    current_row_bottom = cfg.page_margin_grid
    current_row_y = cfg.page_margin_grid

    live = page_state.live_rect()
    for idx, photo in enumerate(ordered_photos):
        candidate = None
        if current_row:
            candidate = _try_place_with_previous(
                photo, current_row[-1], page_state, cfg, current_row_y
            )

        if candidate is None and current_row:
            row_y = current_row_y
            candidate = _try_place_row_start(
                photo,
                row_y,
                page_state,
                cfg,
                overlap_budget=1,
                anchor_row=list(current_row),
            )
            if candidate is not None:
                current_row = []
                current_row_y = candidate.outer.y
                current_row_bottom = max(current_row_bottom, candidate.outer.y + candidate.outer.h)

        if candidate is None and current_row:
            row_y = max(current_row_bottom, live.y)
            candidate = _try_place_row_start(
                photo,
                row_y,
                page_state,
                cfg,
                overlap_budget=2,
            )
            if candidate is None:
                candidate = _try_place_row_start_scan_downward(
                    photo,
                    row_y + 3,
                    page_state,
                    cfg,
                )
            if candidate is not None:
                current_row = [candidate]
                current_row_y = candidate.outer.y
                current_row_bottom = max(current_row_bottom, candidate.outer.y + candidate.outer.h)

        if candidate is None and not current_row:
            candidate = _try_place_row_start_scan_downward(
                photo,
                live.y,
                page_state,
                cfg,
            )
            if candidate is not None:
                current_row_y = candidate.outer.y

        if candidate is None:
            if idx == 0:
                debug_blob = _first_photo_failure_debug(photo, page_state, cfg)
                raise RuntimeError(
                    "Lower-bound planner could not place the first photo. "
                    "This is a bug.\n"
                    f"{debug_blob}"
                )
            if photo.id in required:
                return LowerBoundPage([], set(), False, 0)
            break

        add_placement_to_page(page_state, candidate)
        placed.append(candidate)
        selected_ids.add(photo.id)
        current_row.append(candidate)
        current_row_bottom = max(current_row_bottom, candidate.outer.y + candidate.outer.h)
        current_row_y = candidate.outer.y

        if candidate.outer.x <= live.x:
            current_row = [candidate]

    all_required_placed = required.issubset(selected_ids)
    if required and not all_required_placed:
        return LowerBoundPage([], set(), False, 0)

    return LowerBoundPage(placed, selected_ids, True, _estimate_score(placed))


def _solve_lower_bound_job(
    photos: list[Any],
    cfg: Any,
    seed: int,
    order: str,
    required_ids: frozenset[int],
    force_ids: frozenset[int],
) -> LowerBoundPage:
    # Keep the placement input order unchanged by construction.
    _ = order
    return _pack_one_page_with_order(
        list(photos), cfg, seed, required_ids, force_ids
    )


def solve_lower_bound_page(
    photos: list[Any],
    cfg: Any,
    *,
    seed: int,
    required_photo_ids: set[int] | None = None,
    force_selected_ids: set[int] | None = None,
) -> LowerBoundPage:
    if not photos:
        return LowerBoundPage([], set(), True, 0)

    required_ids = frozenset((required_photo_ids or set()) | (force_selected_ids or set()))
    force_ids = frozenset(force_selected_ids or set())
    order = "natural"

    result = _solve_lower_bound_job(list(photos), cfg, seed, order, required_ids, force_ids)
    if required_ids and not result.all_required_placed:
        return LowerBoundPage([], set(), False, 0)

    return result


def solve_pages_lower_bound(
    photos: list[Any],
    cfg: Any,
    *,
    seed: int,
    max_pages: int | None = None,
    on_committed_page: Callable[[Any, int], None] | None = None,
) -> list[Any]:
    """Run the fast lower-bound planner across all photos page-by-page."""
    from photobook.collage import PageLayout

    remaining: list[Any] = list(photos)
    pages: list[Any] = []
    page_no = 0

    if max_pages is not None and max_pages <= 0:
        return pages

    while remaining and (max_pages is None or len(pages) < max_pages):
        result = solve_lower_bound_page(
            remaining,
            cfg,
            seed=seed + page_no,
        )
        if not result.placements:
            break

        page_layout = PageLayout(result.placements)
        pages.append(page_layout)
        if on_committed_page is not None:
            on_committed_page(page_layout, len(pages) - 1)
        selected_ids = result.selected_ids
        remaining = [photo for photo in remaining if photo.id not in selected_ids]
        if not selected_ids:
            break
        page_no += 1

    return pages
