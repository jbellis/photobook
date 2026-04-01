"""Tests for the fast lower-bound heuristic planner."""

import photobook.lower_bound as lower_bound
from photobook.collage import Config, PageState, add_placement_to_page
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

        assert reconstructed.outer.contained_in(page_state.live_rect())

        for other in page_state.placements[:-1]:
            assert not reconstructed.outer.intersects(other.outer)

    assert selected_ids == result.selected_ids
    assert result.score == sum(
        p.inner_area - p.occluded_area_est for p in result.placements
    )


def test_lower_bound_first_photo_is_anchored_to_live_top():
    cfg = Config(page_w_in=14.0, page_h_in=11.0)
    photos = [
        make_test_photo(0, outer_w_grid=22, outer_h_grid=16),
        make_test_photo(1, outer_w_grid=22, outer_h_grid=16),
    ]
    result = lower_bound.solve_lower_bound_page(photos, cfg)

    assert result.placements
    bbox = lower_bound._visible_bbox_for_lower_bound(photos[0], cfg)
    assert result.placements[0].outer.y + bbox.y == PageState(cfg=cfg).live_rect().y


def test_solve_lower_bound_page_is_deterministic():
    cfg = Config(page_w_in=20.0, page_h_in=10.0)
    photos = [make_test_photo(i, outer_w_grid=14, outer_h_grid=8, face_count=1) for i in range(12)]
    first = lower_bound.solve_lower_bound_page(photos, cfg)
    second = lower_bound.solve_lower_bound_page(photos, cfg)

    first_layout = [(p.photo_id, p.outer.x, p.outer.y) for p in first.placements]
    second_layout = [(p.photo_id, p.outer.x, p.outer.y) for p in second.placements]
    assert first_layout == second_layout


def test_lower_bound_no_overlap_placement():
    cfg = Config(page_w_in=14.0, page_h_in=11.0)
    photos = [
        make_test_photo(0, outer_w_grid=20, outer_h_grid=16, face_count=0),
        make_test_photo(1, outer_w_grid=20, outer_h_grid=16, face_count=0),
    ]
    result = lower_bound.solve_lower_bound_page(photos, cfg)

    assert len(result.placements) == 2
    first = result.placements[0]
    second = result.placements[1]
    assert not first.outer.intersects(second.outer)
    assert not first.inner.intersects(second.inner)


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


def test_lower_bound_uses_visible_bbox_for_packing() -> None:
    cfg = Config(page_w_in=20.0, page_h_in=20.0, overlap_max=0.5)
    photos = [
        make_test_photo(1, outer_w_grid=20, outer_h_grid=16, face_count=0),
        make_test_photo(
            2,
            outer_w_grid=20,
            outer_h_grid=16,
            face_count=1,
            face_rects_grid=[GridRect(0, 4, 3, 3)],
        ),
    ]
    captured_specs: list[tuple[int, int, int]] = []

    def fake_pack_no_overlap(page_w: int, page_h: int, photo_specs: list[tuple[int, int, int]]):
        del page_w, page_h
        captured_specs.extend(photo_specs)
        return []

    lower_bound._pack_no_overlap_rust.cache_clear()
    original = lower_bound._pack_no_overlap_rust
    lower_bound._pack_no_overlap_rust = lambda: fake_pack_no_overlap
    try:
        result = lower_bound.solve_lower_bound_page(photos, cfg)
    finally:
        lower_bound._pack_no_overlap_rust = original

    assert result.placements == []
    assert captured_specs == [
        (1, 14, 10),
        (2, 17, 10),
    ]


def test_lower_bound_reconstructs_outer_origin_from_visible_bbox() -> None:
    cfg = Config(page_w_in=20.0, page_h_in=20.0, overlap_max=0.5)
    photo = make_test_photo(
        1,
        outer_w_grid=20,
        outer_h_grid=16,
        face_count=1,
        face_rects_grid=[GridRect(0, 4, 3, 3)],
    )

    def fake_pack_no_overlap(page_w: int, page_h: int, photo_specs: list[tuple[int, int, int]]):
        del page_w, page_h
        assert photo_specs == [(1, 17, 10)]
        return [(1, 5, 7, 17, 10)]

    lower_bound._pack_no_overlap_rust.cache_clear()
    original = lower_bound._pack_no_overlap_rust
    lower_bound._pack_no_overlap_rust = lambda: fake_pack_no_overlap
    try:
        result = lower_bound.solve_lower_bound_page([photo], cfg)
    finally:
        lower_bound._pack_no_overlap_rust = original

    live = PageState(cfg=cfg).live_rect()
    assert len(result.placements) == 1
    assert result.placements[0].outer.x == live.x + 6
    assert result.placements[0].outer.y == live.y + 5


def test_last_page_no_overlap_can_align_right() -> None:
    cfg = Config(page_w_in=20.0, page_h_in=20.0, overlap_max=0.5)
    photos = [
        make_test_photo(1, outer_w_grid=8, outer_h_grid=6, face_count=1),
        make_test_photo(2, outer_w_grid=6, outer_h_grid=5, face_count=1),
    ]

    def fake_pack_no_overlap(page_w: int, page_h: int, photo_specs: list[tuple[int, int, int]]):
        del page_w, page_h
        assert photo_specs == [(1, 8, 6), (2, 6, 5)]
        return [(1, 0, 0, 8, 6), (2, 8, 0, 6, 5)]

    lower_bound._pack_no_overlap_rust.cache_clear()
    original = lower_bound._pack_no_overlap_rust
    lower_bound._pack_no_overlap_rust = lambda: fake_pack_no_overlap
    try:
        result = lower_bound.solve_last_page_no_overlap(
            photos,
            cfg,
            align_right=True,
        )
    finally:
        lower_bound._pack_no_overlap_rust = original

    live = PageState(cfg=cfg).live_rect()
    assert len(result.placements) == 2
    assert result.placements[0].outer.x == live.x2 - 8
    assert result.placements[1].outer.x == live.x2 - 14
    assert all(pl.outer.y == live.y for pl in result.placements)
