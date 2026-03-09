"""Tests for the fast lower-bound heuristic planner."""

import photobook.lower_bound as lower_bound
from photobook.collage import Config, PageState, add_placement_to_page, _placement_valid
from photobook.rect import GridRect
from conftest import make_test_photo


def test_lower_bound_page_is_reconstructable_and_self_consistent(default_config: Config):
    cfg = default_config
    photos = [make_test_photo(i, outer_w_grid=12, outer_h_grid=10) for i in range(6)]
    result = lower_bound.solve_lower_bound_page(
        photos,
        cfg,
        seed=123,
    )

    assert result.placements
    photo_by_id = {p.id: p for p in photos}
    page_state = PageState(cfg=cfg)

    selected_ids: set[int] = set()
    for placement in result.placements:
        photo = photo_by_id[placement.photo_id]
        reconstructed = lower_bound._placement_valid_lower_bound(
            photo,
            page_state,
            placement.outer.x,
            placement.outer.y,
            return_reason=True,
        )
        assert not isinstance(reconstructed, tuple)
        add_placement_to_page(page_state, reconstructed)
        selected_ids.add(placement.photo_id)

    assert selected_ids == result.selected_ids
    assert result.all_required_placed


def test_lower_bound_first_photo_can_start_below_live_top():
    cfg = Config(page_w_in=14.0, page_h_in=11.0, overlap_max=0.25)
    photos = [
        make_test_photo(
            0,
            outer_w_grid=22,
            outer_h_grid=16,
            face_count=1,
            face_rects_grid=[GridRect(6, -2, 4, 4)],
        ),
        make_test_photo(1, outer_w_grid=22, outer_h_grid=16, face_count=1),
    ]
    result = lower_bound.solve_lower_bound_page(
        photos,
        cfg,
        seed=11,
    )

    assert result.placements
    assert result.placements[0].photo_id == photos[0].id
    assert result.placements[0].outer.y > cfg.page_margin_grid


def test_lower_bound_row_start_scan_finds_later_row_when_local_window_fails():
    cfg = Config(page_w_in=14.0, page_h_in=11.0, overlap_max=0.25)
    anchor_photo = make_test_photo(
        0,
        outer_w_grid=20,
        outer_h_grid=16,
        face_count=1,
        face_rects_grid=[GridRect(0, 12, 52, 6)],
    )
    next_photo = make_test_photo(1, outer_w_grid=20, outer_h_grid=10, face_count=1)

    page_state = PageState(cfg=cfg)
    anchor = _placement_valid(anchor_photo, page_state, 2, 2, return_reason=True)
    assert not isinstance(anchor, tuple)
    add_placement_to_page(page_state, anchor)

    start_y = anchor.outer.y + anchor.outer.h
    local_candidate = lower_bound._try_place_row_start(
        next_photo,
        start_y,
        page_state,
        cfg,
        overlap_budget=2,
    )
    assert local_candidate is None

    scanned_candidate = lower_bound._try_place_row_start_scan_downward(
        next_photo,
        start_y + 3,
        page_state,
        cfg,
    )
    assert scanned_candidate is not None
    assert scanned_candidate.outer.y > start_y + 2


def test_lower_bound_row_strategy_uses_overlap_within_row():
    cfg = Config(page_w_in=20.0, page_h_in=10.0, overlap_max=1.0)
    prev = make_test_photo(0, outer_w_grid=14, outer_h_grid=8, face_count=1)
    nxt = make_test_photo(1, outer_w_grid=14, outer_h_grid=8, face_count=1)

    page_state = PageState(cfg=cfg)
    prev_placement = _placement_valid(prev, page_state, 2, 2, return_reason=True)
    assert not isinstance(prev_placement, tuple)
    add_placement_to_page(page_state, prev_placement)

    candidate = lower_bound._try_place_with_previous(
        nxt,
        page_state.placements[0],
        page_state,
        cfg,
        row_y=2,
    )
    assert candidate is not None
    overlap = candidate.inner.intersection_area(page_state.placements[0].inner)
    assert overlap > 0
    assert candidate.inner.intersection_area(page_state.placements[0].inner) > 0


def test_lower_bound_row_start_prefers_anchor_overlap():
    cfg = Config(page_w_in=20.0, page_h_in=11.0)
    anchor_photo = make_test_photo(0, outer_w_grid=14, outer_h_grid=18, face_count=1)
    next_photo = make_test_photo(1, outer_w_grid=14, outer_h_grid=18, face_count=1)

    page_state = PageState(cfg=cfg)
    anchor = _placement_valid(anchor_photo, page_state, 34, 2, return_reason=True)
    assert not isinstance(anchor, tuple)
    add_placement_to_page(page_state, anchor)

    candidate = lower_bound._try_place_row_start(
        next_photo,
        anchor.outer.y + anchor.outer.h - 1,
        page_state,
        cfg,
        overlap_budget=2,
        anchor_row=[anchor],
    )
    assert candidate is not None
    assert candidate.inner.intersection_area(anchor.inner) > 0
    # A non-overlapping first-x placement would start much earlier on the row.
    assert candidate.outer.x > 20


def test_lower_bound_in_row_placements_use_local_row_y():
    cfg = Config(page_w_in=20.0, page_h_in=10.0)
    photos = [make_test_photo(i, outer_w_grid=14, outer_h_grid=8, face_count=1) for i in range(12)]
    result = lower_bound.solve_lower_bound_page(
        photos,
        cfg,
        seed=9,
    )
    assert result.placements

    row_y = result.placements[0].outer.y
    for prev, curr in zip(result.placements, result.placements[1:]):
        if curr.outer.x <= prev.outer.x:
            row_y = curr.outer.y
            continue
        assert abs(curr.outer.y - row_y) <= 1


def test_lower_bound_faceless_photo_can_overlap_previous_row():
    cfg = Config(page_w_in=14.0, page_h_in=11.0, overlap_max=0.4)
    photos = [
        make_test_photo(0, outer_w_grid=52, outer_h_grid=16, face_count=0),
        make_test_photo(1, outer_w_grid=52, outer_h_grid=16, face_count=0),
    ]
    result = lower_bound.solve_lower_bound_page(
        photos,
        cfg,
        seed=3,
    )

    assert len(result.placements) >= 2
    first = result.placements[0]
    second = result.placements[1]
    assert second.inner.y <= first.inner.y2


def test_solve_pages_lower_bound_keeps_unique_photo_ids_across_pages():
    cfg = Config(page_w_in=6.0, page_h_in=6.0, overlap_max=1.0, margin_in=0.25, page_margin_in=0.5)
    photos = [make_test_photo(i, outer_w_grid=20, outer_h_grid=20, face_count=1) for i in range(6)]
    pages = lower_bound.solve_pages_lower_bound(
        photos,
        cfg,
        seed=7,
        max_pages=2,
    )

    assert pages
    placed_ids = [pl.photo_id for pg in pages for pl in pg.placements]
    assert len(placed_ids) == len(set(placed_ids))
    assert len(pages) <= 2
    assert set(placed_ids).issubset({p.id for p in photos})


def test_solve_lower_bound_page_keeps_sorted_prefix():
    cfg = Config(page_w_in=20.0, page_h_in=20.0)
    photos = [
        make_test_photo(0, outer_w_grid=10, outer_h_grid=10),
        make_test_photo(1, outer_w_grid=120, outer_h_grid=10),
        make_test_photo(2, outer_w_grid=10, outer_h_grid=10),
    ]
    result = lower_bound.solve_lower_bound_page(photos, cfg, seed=0)

    assert len(result.placements) == 1
    assert result.selected_ids == {0}
