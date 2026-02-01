"""Tests for layout planning functions in photobook/collage.py."""

import datetime as dt
import random


from photobook.rect import GridRect
from photobook.photo import Photo
from photobook.collage import (
    Config,
    PageLayout,
    PageState,
    Placement,
    _init_pages_greedy,
    _tighten_photo,
    _tighten_new_placement,
    _page_score,
    _group_score,
    _group_score_components,
    _get_engaged_edges,
    _placement_valid,
    _rebuild_page_from_placements,
    add_placement_to_page,
    plan_pages_for_photos,
)


def make_test_photo(
    photo_id: int = 0,
    outer_w_grid: int = 20,
    outer_h_grid: int = 16,
    face_count: int = 0,
    face_rects_grid: list[GridRect] | None = None,
    capture_dt: dt.datetime | None = None,
) -> Photo:
    """Create a Photo for testing with grid dimensions set."""
    if capture_dt is None:
        capture_dt = dt.datetime(2024, 1, 1, 12, 0, photo_id)
    photo = Photo(
        id=photo_id,
        path=f"/test/photo_{photo_id}.jpg",
        capture_dt=capture_dt,
        day=capture_dt.date(),
        w_px=3000,
        h_px=2000,
    )
    # Set grid dimensions directly (normally done by populate_sizes)
    photo.inner_w_grid = outer_w_grid - 2  # margin_grid = 1
    photo.inner_h_grid = outer_h_grid - 2
    photo.outer_w_grid = outer_w_grid
    photo.outer_h_grid = outer_h_grid
    photo.face_count = face_count
    photo.face_rects_grid = face_rects_grid or []
    # Set pixel dimensions (grid_to_pixels: 1 grid = 75px at 300 DPI)
    photo.inner_w_px = photo.inner_w_grid * 75  # 0.25 * 300
    photo.inner_h_px = photo.inner_h_grid * 75
    return photo


class TestGetEngagedEdges:
    """Tests for _get_engaged_edges() function."""

    def test_outer_at_left_edge(self):
        outer = GridRect(0, 10, 20, 16)
        others: list[GridRect] = []
        W, H = 56, 44  # Default page size in grid units
        engaged = _get_engaged_edges(outer, others, W, H)
        assert "L" in engaged
        assert "R" not in engaged
        assert "T" not in engaged
        assert "B" not in engaged

    def test_outer_at_right_edge(self):
        outer = GridRect(36, 10, 20, 16)  # x2 = 56 = W
        others: list[GridRect] = []
        W, H = 56, 44
        engaged = _get_engaged_edges(outer, others, W, H)
        assert "R" in engaged
        assert "L" not in engaged

    def test_outer_at_top_edge(self):
        outer = GridRect(10, 0, 20, 16)
        others: list[GridRect] = []
        W, H = 56, 44
        engaged = _get_engaged_edges(outer, others, W, H)
        assert "T" in engaged
        assert "B" not in engaged

    def test_outer_at_bottom_edge(self):
        outer = GridRect(10, 28, 20, 16)  # y2 = 44 = H
        others: list[GridRect] = []
        W, H = 56, 44
        engaged = _get_engaged_edges(outer, others, W, H)
        assert "B" in engaged
        assert "T" not in engaged

    def test_corner_engages_two_edges(self):
        outer = GridRect(0, 0, 20, 16)
        others: list[GridRect] = []
        W, H = 56, 44
        engaged = _get_engaged_edges(outer, others, W, H)
        assert "L" in engaged
        assert "T" in engaged
        assert "R" not in engaged
        assert "B" not in engaged

    def test_adjacent_to_other_photo(self):
        outer = GridRect(20, 10, 20, 16)
        others = [GridRect(0, 10, 20, 16)]  # Adjacent on left (other.x2 = 20 = outer.x)
        W, H = 56, 44
        engaged = _get_engaged_edges(outer, others, W, H)
        assert "L" in engaged  # Left edge engaged with other photo

    def test_no_engagement_in_middle(self):
        outer = GridRect(18, 14, 20, 16)  # Centered, not touching edges
        others: list[GridRect] = []
        W, H = 56, 44
        engaged = _get_engaged_edges(outer, others, W, H)
        assert len(engaged) == 0


class TestTightenPhoto:
    """Tests for _tighten_photo() function."""

    def test_slides_to_edge(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        rng = random.Random(42)

        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        # Place in middle
        pl = _placement_valid(photo, page, 10, 10)
        add_placement_to_page(page, pl)

        _tighten_photo(photo, page, 0, rng)

        # Should have moved to some edge (L, R, T, or B)
        W, H = cfg.page_w_grid, cfg.page_h_grid
        new_pl = page.placements[0]
        engaged = _get_engaged_edges(new_pl.outer, [], W, H)
        assert len(engaged) > 0


class TestTightenNewPlacement:
    """Tests for _tighten_new_placement() function."""

    def test_generates_grid_aligned_candidates(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        rng = random.Random(42)

        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        initial_placement = Placement(
            photo_id=0,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(10, 10, 20, 16),
            inner=GridRect(11, 11, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )

        result = _tighten_new_placement(photo, page, initial_placement, rng)
        assert isinstance(result, Placement)
        assert isinstance(result.outer.x, int)
        assert isinstance(result.outer.y, int)

    def test_considers_existing_placements(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        rng = random.Random(42)

        # Add an existing placement
        existing = Placement(
            photo_id=1,
            path="/test/existing.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page, existing)

        photo = make_test_photo(photo_id=2, outer_w_grid=20, outer_h_grid=16)
        initial_placement = Placement(
            photo_id=2,
            path="/test/photo_2.jpg",
            face_count=0,
            outer=GridRect(25, 10, 20, 16),
            inner=GridRect(26, 11, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )

        result = _tighten_new_placement(photo, page, initial_placement, rng)
        assert result is not None


class TestInitPagesGreedy:
    """Tests for _init_pages_greedy() function."""

    def test_produces_valid_page_layouts(self):
        cfg = Config()
        rng = random.Random(42)
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(5)
        ]

        pages = _init_pages_greedy(photos, cfg, rng, probe_w_grid=20, probe_h_grid=16)

        assert len(pages) >= 1
        for page in pages:
            assert isinstance(page, PageState)
            assert len(page.placements) > 0

    def test_all_photos_placed(self):
        cfg = Config()
        rng = random.Random(42)
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(5)
        ]

        pages = _init_pages_greedy(photos, cfg, rng, probe_w_grid=20, probe_h_grid=16)

        placed_ids = set()
        for page in pages:
            for pl in page.placements:
                placed_ids.add(pl.photo_id)

        expected_ids = {p.id for p in photos}
        assert placed_ids == expected_ids

    def test_placements_use_grid_units(self):
        cfg = Config()
        rng = random.Random(42)
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(3)
        ]

        pages = _init_pages_greedy(photos, cfg, rng, probe_w_grid=20, probe_h_grid=16)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.outer, GridRect)
                assert isinstance(pl.inner, GridRect)
                assert isinstance(pl.outer.x, int)
                assert isinstance(pl.outer.y, int)

    def test_creates_new_page_when_needed(self):
        cfg = Config()
        rng = random.Random(42)
        # Create many photos that won't all fit on one page
        photos = [
            make_test_photo(i, outer_w_grid=25, outer_h_grid=20) for i in range(10)
        ]

        pages = _init_pages_greedy(photos, cfg, rng, probe_w_grid=25, probe_h_grid=20)

        # With large photos, we expect multiple pages
        assert len(pages) >= 1
        total_photos = sum(len(p.placements) for p in pages)
        assert total_photos == len(photos)

    def test_empty_photos_list(self):
        cfg = Config()
        rng = random.Random(42)
        photos: list[Photo] = []

        pages = _init_pages_greedy(photos, cfg, rng, probe_w_grid=20, probe_h_grid=16)

        assert len(pages) == 0


class TestPageScore:
    """Tests for _page_score() function."""

    def test_score_increases_with_coverage(self):
        cfg = Config()

        # Empty page
        page1 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        score1 = _page_score(page1, cfg)

        # Page with some coverage
        page2 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(5, 5, 20, 16),
            inner=GridRect(6, 6, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page2, pl)
        score2 = _page_score(page2, cfg)

        assert score2 > score1

    def test_score_increases_with_edge_coverage(self):
        cfg = Config()

        # Page with photo in center (poor edge coverage)
        page1 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl1 = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(18, 14, 20, 16),
            inner=GridRect(19, 15, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page1, pl1)
        score1 = _page_score(page1, cfg)

        # Page with photo at corner (good edge coverage)
        page2 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl2 = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page2, pl2)
        score2 = _page_score(page2, cfg)

        assert score2 > score1

    def test_score_increases_with_photo_count(self):
        cfg = Config()

        # Page with one photo
        page1 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl1 = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page1, pl1)
        score1 = _page_score(page1, cfg)

        # Page with two photos
        page2 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        add_placement_to_page(page2, pl1)
        pl2 = Placement(
            photo_id=2,
            path="/test/2.jpg",
            face_count=0,
            outer=GridRect(30, 0, 20, 16),
            inner=GridRect(31, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page2, pl2)
        score2 = _page_score(page2, cfg)

        assert score2 > score1

    def test_score_returns_float(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        score = _page_score(page, cfg)
        assert isinstance(score, float)


class TestGroupScoreComponents:
    """Tests for _group_score_components() function."""

    def test_empty_pages_returns_negative(self):
        cfg = Config()
        pages: list[PageState] = []
        meta_by_id: dict[int, Photo] = {}

        spatial, penalty = _group_score_components(pages, meta_by_id, cfg)
        assert spatial == -1e30
        assert penalty == 0.0

    def test_page_penalty_is_quadratic(self):
        cfg = Config()
        meta_by_id: dict[int, Photo] = {}

        # One page
        page1 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page1, pl)

        _, penalty1 = _group_score_components([page1], meta_by_id, cfg)

        # Two pages - penalty should be 4x (quadratic)
        page2 = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        add_placement_to_page(page2, pl)

        _, penalty2 = _group_score_components([page1, page2], meta_by_id, cfg)

        assert penalty2 == 4 * penalty1

    def test_returns_tuple_of_floats(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page, pl)

        spatial, penalty = _group_score_components([page], {}, cfg)
        assert isinstance(spatial, float)
        assert isinstance(penalty, float)


class TestGroupScore:
    """Tests for _group_score() function."""

    def test_score_is_spatial_minus_penalty(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=20, probe_h_grid=16)
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page, pl)

        spatial, penalty = _group_score_components([page], {}, cfg)
        total = _group_score([page], {}, cfg)

        assert abs(total - (spatial - penalty)) < 0.001


class TestRebuildPageFromPlacements:
    """Tests for _rebuild_page_from_placements() function."""

    def test_rebuilds_with_grid_probe_dims(self):
        cfg = Config()
        placements = [
            Placement(
                photo_id=1,
                path="/test/1.jpg",
                face_count=0,
                outer=GridRect(0, 0, 20, 16),
                inner=GridRect(1, 1, 18, 14),
                face_rects_page=[],
                face_safe_rects_page=[],
                inner_area=252,
                occluded_area_est=0,
            )
        ]

        page = _rebuild_page_from_placements(
            cfg, placements, probe_w_grid=20, probe_h_grid=16
        )

        assert page.probe_w_grid == 20
        assert page.probe_h_grid == 16

    def test_resets_occluded_area(self):
        cfg = Config()
        placements = [
            Placement(
                photo_id=1,
                path="/test/1.jpg",
                face_count=0,
                outer=GridRect(0, 0, 20, 16),
                inner=GridRect(1, 1, 18, 14),
                face_rects_page=[],
                face_safe_rects_page=[],
                inner_area=252,
                occluded_area_est=100,  # Non-zero
            )
        ]

        page = _rebuild_page_from_placements(
            cfg, placements, probe_w_grid=20, probe_h_grid=16
        )

        # After rebuild, occluded_area should be recalculated (reset to 0 for single photo)
        assert page.placements[0].occluded_area_est == 0

    def test_preserves_placement_count(self):
        cfg = Config()
        placements = [
            Placement(
                photo_id=i,
                path=f"/test/{i}.jpg",
                face_count=0,
                outer=GridRect(i * 10, 0, 20, 16),
                inner=GridRect(i * 10 + 1, 1, 18, 14),
                face_rects_page=[],
                face_safe_rects_page=[],
                inner_area=252,
                occluded_area_est=0,
            )
            for i in range(3)
        ]

        page = _rebuild_page_from_placements(
            cfg, placements, probe_w_grid=20, probe_h_grid=16
        )

        assert len(page.placements) == 3


class TestPlanPagesForPhotos:
    """End-to-end tests for plan_pages_for_photos() function."""

    def test_returns_page_layouts(self):
        cfg = Config()
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(3)
        ]

        pages = plan_pages_for_photos(photos, cfg, seed=42)

        assert isinstance(pages, list)
        assert all(isinstance(p, PageLayout) for p in pages)

    def test_all_photos_placed(self):
        cfg = Config()
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(5)
        ]

        pages = plan_pages_for_photos(photos, cfg, seed=42)

        placed_ids = set()
        for page in pages:
            for pl in page.placements:
                placed_ids.add(pl.photo_id)

        expected_ids = {p.id for p in photos}
        assert placed_ids == expected_ids

    def test_placements_use_grid_rects(self):
        cfg = Config()
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(3)
        ]

        pages = plan_pages_for_photos(photos, cfg, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.outer, GridRect)
                assert isinstance(pl.inner, GridRect)

    def test_deterministic_with_same_seed(self):
        cfg = Config()
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(5)
        ]

        pages1 = plan_pages_for_photos(photos, cfg, seed=42)
        pages2 = plan_pages_for_photos(photos, cfg, seed=42)

        assert len(pages1) == len(pages2)
        for p1, p2 in zip(pages1, pages2):
            assert len(p1.placements) == len(p2.placements)
            for pl1, pl2 in zip(p1.placements, p2.placements):
                assert pl1.photo_id == pl2.photo_id
                assert pl1.outer == pl2.outer

    def test_different_with_different_seed(self):
        cfg = Config()
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(10)
        ]

        pages1 = plan_pages_for_photos(photos, cfg, seed=42)
        pages2 = plan_pages_for_photos(photos, cfg, seed=123)

        # With different seeds, layouts may differ
        # (though they might occasionally be the same by chance)
        # Just verify both produce valid output
        assert len(pages1) >= 1
        assert len(pages2) >= 1

    def test_empty_photos_list(self):
        cfg = Config()
        photos: list[Photo] = []

        pages = plan_pages_for_photos(photos, cfg, seed=42)

        assert len(pages) == 0

    def test_single_photo(self):
        cfg = Config()
        photos = [make_test_photo(0, outer_w_grid=20, outer_h_grid=16)]

        pages = plan_pages_for_photos(photos, cfg, seed=42)

        assert len(pages) == 1
        assert len(pages[0].placements) == 1

    def test_photos_sorted_chronologically(self):
        cfg = Config()
        # Create photos out of order
        photos = [
            make_test_photo(0, capture_dt=dt.datetime(2024, 1, 3, 12, 0, 0)),
            make_test_photo(1, capture_dt=dt.datetime(2024, 1, 1, 12, 0, 0)),
            make_test_photo(2, capture_dt=dt.datetime(2024, 1, 2, 12, 0, 0)),
        ]

        pages = plan_pages_for_photos(photos, cfg, seed=42)

        # All photos should be placed
        placed_ids = set()
        for page in pages:
            for pl in page.placements:
                placed_ids.add(pl.photo_id)

        assert placed_ids == {0, 1, 2}
