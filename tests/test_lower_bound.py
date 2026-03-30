"""Tests for the fast lower-bound heuristic planner."""

import photobook.lower_bound as lower_bound
from photobook.collage import Config, PageState, add_placement_to_page
from conftest import make_test_photo


def test_lower_bound_page_is_reconstructable_and_self_consistent(
    default_config: Config,
):
    from photobook.collage import _protected_rect_for_placement

    cfg = default_config
    photos = [make_test_photo(i, outer_w_grid=12, outer_h_grid=10) for i in range(6)]
    result = lower_bound.solve_lower_bound_page(photos, cfg)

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

        assert _protected_rect_for_placement(
            reconstructed, cfg
        ).contained_in(page_state.live_rect())

        for other in page_state.placements[:-1]:
            assert not reconstructed.inner.intersects(_protected_rect_for_placement(other, cfg))

    assert selected_ids == result.selected_ids
    assert result.score == sum(p.inner_area for p in result.placements)


def test_lower_bound_first_photo_is_anchored_to_live_top(
    default_config: Config,
):
    from dataclasses import replace

    from photobook.collage import PageState, _protected_rect_for_placement
    from photobook.lower_bound import solve_lower_bound_page
    from tests.test_placement import make_test_photo

    cfg = replace(default_config, crop_max=0.25)
    photos = [
        make_test_photo(photo_id=1, outer_w_grid=20, outer_h_grid=16),
        make_test_photo(photo_id=2, outer_w_grid=12, outer_h_grid=16),
    ]
    result = solve_lower_bound_page(photos, cfg)

    assert result.placements
    live = PageState(cfg=cfg).live_rect()
    protected = _protected_rect_for_placement(result.placements[0], cfg)

    assert protected.y == live.y


def test_solve_lower_bound_page_is_deterministic():
    cfg = Config(page_w_in=20.0, page_h_in=10.0)
    from photobook.lower_bound import solve_lower_bound_page

    photos = [
        make_test_photo(i, outer_w_grid=14, outer_h_grid=8, face_count=1)
        for i in range(12)
    ]
    first = solve_lower_bound_page(photos, cfg)
    second = solve_lower_bound_page(photos, cfg)

    first_layout = [(p.photo_id, p.outer.x, p.outer.y) for p in first.placements]
    second_layout = [(p.photo_id, p.outer.x, p.outer.y) for p in second.placements]
    assert first_layout == second_layout


def test_lower_bound_no_overlap_placement(
    default_config: Config,
):
    from dataclasses import replace

    from photobook.collage import _protected_rect_for_placement
    from photobook.lower_bound import solve_lower_bound_page
    from tests.test_placement import make_test_photo

    cfg = replace(default_config, crop_max=0.25)
    photos = [
        make_test_photo(photo_id=1, outer_w_grid=20, outer_h_grid=16),
        make_test_photo(photo_id=2, outer_w_grid=8, outer_h_grid=16),
        make_test_photo(photo_id=3, outer_w_grid=12, outer_h_grid=12),
    ]
    result = solve_lower_bound_page(photos, cfg)

    for upper_index, upper in enumerate(result.placements):
        for lower in result.placements[:upper_index]:
            assert not upper.inner.intersects(_protected_rect_for_placement(lower, cfg))


def test_solve_pages_lower_bound_keeps_unique_photo_ids_across_pages():
    cfg = Config(
        page_w_in=6.0,
        page_h_in=6.0,
        crop_max=1.0,
        margin_in=0.25,
        page_margin_in=0.5,
    )
    photos = [
        make_test_photo(i, outer_w_grid=20, outer_h_grid=20, face_count=1)
        for i in range(6)
    ]
    pages = lower_bound.solve_pages_lower_bound(
        photos,
        cfg,
        max_pages=2,
    )

    assert pages
    placed_ids = [pl.photo_id for pg in pages for pl in pg.placements]
    assert len(placed_ids) == len(set(placed_ids))
    assert len(pages) <= 2
    assert set(placed_ids).issubset({p.id for p in photos})


def test_solve_lower_bound_page_skips_large_then_places_smaller_later():
    cfg = Config(page_w_in=20.0, page_h_in=20.0)
    photos = [
        make_test_photo(0, outer_w_grid=200, outer_h_grid=10),
        make_test_photo(1, outer_w_grid=8, outer_h_grid=8),
        make_test_photo(2, outer_w_grid=8, outer_h_grid=8),
        make_test_photo(3, outer_w_grid=8, outer_h_grid=8),
    ]
    result = lower_bound.solve_lower_bound_page(photos, cfg)

    assert len(result.placements) == 3
    assert result.selected_ids == {1, 2, 3}


def test_solve_lower_bound_page_required_photo_ids_are_all_or_nothing() -> None:
    from photobook.collage import Config
    from photobook.lower_bound import solve_lower_bound_page
    from tests.test_placement import make_test_photo

    cfg = Config(crop_max=0.10, page_time=0.25)
    photos = [
        make_test_photo(photo_id=1, outer_w_grid=60, outer_h_grid=44),
        make_test_photo(photo_id=2, outer_w_grid=60, outer_h_grid=44),
    ]

    partial = solve_lower_bound_page(photos, cfg)
    assert len(partial.placements) == 1

    forced = solve_lower_bound_page(photos, cfg, required_photo_ids={1, 2})
    assert forced.placements == []
    assert forced.selected_ids == set()
