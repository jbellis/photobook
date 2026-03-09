"""Tests for the fast lower-bound heuristic planner."""

import photobook.lower_bound as lower_bound
from photobook.collage import Config, PageState, add_placement_to_page, _placement_valid
from photobook.rect import GridRect
from conftest import make_test_photo


def test_lower_bound_page_is_reconstructable_and_self_consistent(default_config: Config):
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

    assert selected_ids == result.selected_ids
    assert result.score == sum(
        p.inner_area - p.occluded_area_est for p in result.placements
    )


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
    result = lower_bound.solve_lower_bound_page(photos, cfg)

    assert result.placements
    assert result.placements[0].photo_id == photos[0].id
    assert result.placements[0].outer.y > cfg.page_margin_grid


def test_solve_lower_bound_page_is_deterministic():
    cfg = Config(page_w_in=20.0, page_h_in=10.0)
    photos = [make_test_photo(i, outer_w_grid=14, outer_h_grid=8, face_count=1) for i in range(12)]
    first = lower_bound.solve_lower_bound_page(photos, cfg)
    second = lower_bound.solve_lower_bound_page(photos, cfg)

    first_layout = [(p.photo_id, p.outer.x, p.outer.y) for p in first.placements]
    second_layout = [(p.photo_id, p.outer.x, p.outer.y) for p in second.placements]
    assert first_layout == second_layout


def test_lower_bound_faceless_photo_can_overlap_previous_row():
    cfg = Config(page_w_in=14.0, page_h_in=11.0, overlap_max=0.4)
    photos = [
        make_test_photo(0, outer_w_grid=52, outer_h_grid=16, face_count=0),
        make_test_photo(1, outer_w_grid=52, outer_h_grid=16, face_count=0),
    ]
    result = lower_bound.solve_lower_bound_page(photos, cfg)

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
    result = lower_bound.solve_lower_bound_page(photos, cfg)

    assert len(result.placements) == 1
    assert result.selected_ids == {0}
