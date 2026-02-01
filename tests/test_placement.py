"""Tests for Placement and PageState with integer grid coordinates."""

import datetime as dt
import random
from dataclasses import dataclass

from photobook.rect import GridRect
from photobook.photo import Photo
from photobook.collage import (
    Config,
    Placement,
    PageState,
    _conservative_probe_outer_dims_from_photos,
    _conservative_probe_outer_dims_from_placements,
    _placement_valid,
    _candidate_score,
    try_place_photo,
    add_placement_to_page,
    interval_union_length,
    interval_delta,
)


class TestConfigGridProperties:
    """Tests for Config grid unit properties."""

    def test_default_page_dimensions_grid(self):
        cfg = Config()
        # 14" / 0.25" = 56 grid units
        assert cfg.page_w_grid == 56
        # 11" / 0.25" = 44 grid units
        assert cfg.page_h_grid == 44

    def test_margin_grid(self):
        cfg = Config()
        # 0.25" = 1 grid unit
        assert cfg.margin_grid == 1

    def test_page_margin_grid(self):
        cfg = Config()
        # 0.5" = 2 grid units
        assert cfg.page_margin_grid == 2

    def test_face_safe_grid(self):
        cfg = Config()
        # 0.5" = 2 grid units
        assert cfg.face_safe_grid == 2

    def test_off_page_margin_grid(self):
        cfg = Config()
        # 1.0" = 4 grid units
        assert cfg.off_page_margin_grid == 4

    def test_custom_page_dimensions(self):
        cfg = Config(page_w_in=8.5, page_h_in=11.0)
        # 8.5" / 0.25" = 34 grid units
        assert cfg.page_w_grid == 34
        # 11" / 0.25" = 44 grid units
        assert cfg.page_h_grid == 44


class TestPlacementConstruction:
    """Tests for Placement dataclass with GridRect."""

    def test_basic_placement(self):
        outer = GridRect(0, 0, 20, 16)
        inner = GridRect(1, 1, 18, 14)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=outer,
            inner=inner,
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=inner.area,
            occluded_area_est=0,
        )
        assert pl.outer.w == 20
        assert pl.outer.h == 16
        assert pl.inner.w == 18
        assert pl.inner.h == 14
        assert pl.inner_area == 18 * 14
        # Default pixel dimensions
        assert pl.inner_w_px == 0
        assert pl.inner_h_px == 0

    def test_placement_with_faces(self):
        outer = GridRect(0, 0, 20, 16)
        inner = GridRect(1, 1, 18, 14)
        face_rect = GridRect(5, 5, 4, 4)
        face_safe = GridRect(3, 3, 8, 8)  # Expanded by face_safe_grid=2
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=1,
            outer=outer,
            inner=inner,
            face_rects_page=[face_rect],
            face_safe_rects_page=[face_safe],
            inner_area=inner.area,
            occluded_area_est=0,
        )
        assert len(pl.face_rects_page) == 1
        assert len(pl.face_safe_rects_page) == 1
        assert isinstance(pl.face_rects_page[0], GridRect)
        assert isinstance(pl.face_safe_rects_page[0], GridRect)

    def test_placement_occluded_area_is_int(self):
        outer = GridRect(0, 0, 10, 10)
        inner = GridRect(1, 1, 8, 8)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=outer,
            inner=inner,
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=64,
            occluded_area_est=10,
        )
        assert isinstance(pl.occluded_area_est, int)
        assert pl.occluded_area_est == 10

    def test_placement_with_pixel_dimensions(self):
        outer = GridRect(0, 0, 20, 16)
        inner = GridRect(1, 1, 18, 14)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=outer,
            inner=inner,
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=inner.area,
            occluded_area_est=0,
            inner_w_px=1300,
            inner_h_px=1000,
        )
        assert pl.inner_w_px == 1300
        assert pl.inner_h_px == 1000


class TestPageStateGridRects:
    """Tests for PageState returning GridRect from rect methods."""

    def test_page_rect_returns_gridrect(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        rect = page.page_rect()
        assert isinstance(rect, GridRect)
        assert rect.x == 0
        assert rect.y == 0
        assert rect.w == 56  # 14" / 0.25"
        assert rect.h == 44  # 11" / 0.25"

    def test_live_rect_returns_gridrect(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        rect = page.live_rect()
        assert isinstance(rect, GridRect)
        # Live rect starts at page_margin (2 grid units)
        assert rect.x == 2
        assert rect.y == 2
        # Width = page_w - 2*page_margin = 56 - 4 = 52
        assert rect.w == 52
        # Height = page_h - 2*page_margin = 44 - 4 = 40
        assert rect.h == 40

    def test_candidate_rect_returns_gridrect(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        rect = page.candidate_rect()
        assert isinstance(rect, GridRect)
        # Candidate rect extends by off_page_margin (4 grid units)
        assert rect.x == -4
        assert rect.y == -4
        # Width = page_w + 2*off_page_margin = 56 + 8 = 64
        assert rect.w == 64
        # Height = page_h + 2*off_page_margin = 44 + 8 = 52
        assert rect.h == 52

    def test_live_rect_dimensions(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        live = page.live_rect()
        # Live area should be inside the page
        page_rect = page.page_rect()
        assert live.x >= page_rect.x
        assert live.y >= page_rect.y
        assert live.x2 <= page_rect.x2
        assert live.y2 <= page_rect.y2


class TestPageStateGridCalculations:
    """Tests for PageState grid-based calculations."""

    def test_grid_dimensions_from_live_rect(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        live = page.live_rect()
        # Grid dimensions should match live rect
        assert page.grid_nx == live.w
        assert page.grid_ny == live.h
        assert page.grid_total == live.w * live.h

    def test_candidate_bounds_returns_ints(self):
        cfg = Config()
        page = PageState(cfg=cfg)

        @dataclass
        class MockPhoto:
            outer_w_grid: int = 20
            outer_h_grid: int = 16

        photo = MockPhoto()
        x_min, x_max, y_min, y_max = page.candidate_bounds(photo)
        assert isinstance(x_min, int)
        assert isinstance(x_max, int)
        assert isinstance(y_min, int)
        assert isinstance(y_max, int)
        # x_min = -off_page_margin = -4
        assert x_min == -4
        # x_max = page_w - outer_w + margin = 56 - 20 + 4 = 40
        assert x_max == 40
        # y_min = -4
        assert y_min == -4
        # y_max = page_h - outer_h + margin = 44 - 16 + 4 = 32
        assert y_max == 32

    def test_coverage_frac_empty(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        assert page.coverage_frac() == 0.0

    def test_cells_for_rect_basic(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        live = page.live_rect()
        # A rect fully inside live area
        r = GridRect(live.x, live.y, 5, 5)
        cells = page._cells_for_rect(r)
        assert len(cells) == 25  # 5x5

    def test_cells_for_rect_partial_overlap(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        # Rect starting at 0,0 (outside live area which starts at 2,2)
        r = GridRect(0, 0, 5, 5)
        cells = page._cells_for_rect(r)
        # Only the part inside live area (3x3 from (2,2) to (5,5))
        assert len(cells) == 9

    def test_add_covered_and_delta(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        live = page.live_rect()

        r1 = GridRect(live.x, live.y, 5, 5)
        delta1 = page.coverage_delta_area(r1)
        assert delta1 == 25

        page.add_covered(r1)
        assert len(page.covered_cells) == 25

        # Same rect should have 0 delta now
        delta2 = page.coverage_delta_area(r1)
        assert delta2 == 0


class TestPageStateValidLocations:
    """Tests for valid_locations using grid coordinates."""

    def test_valid_locations_are_int_tuples(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=10, probe_h_grid=8)
        page.ensure_valid_locations()
        assert len(page.valid_locations) > 0
        for loc in page.valid_locations:
            assert isinstance(loc, tuple)
            assert len(loc) == 2
            assert isinstance(loc[0], int)
            assert isinstance(loc[1], int)

    def test_valid_locations_within_candidate_bounds(self):
        cfg = Config()
        page = PageState(cfg=cfg, probe_w_grid=10, probe_h_grid=8)
        page.ensure_valid_locations()
        cand = page.candidate_rect()
        for x, y in page.valid_locations:
            # Location should allow the probe to fit within candidate area
            assert x >= cand.x
            assert y >= cand.y
            assert x + page.probe_w_grid <= cand.x2
            assert y + page.probe_h_grid <= cand.y2

    def test_no_valid_locations_for_oversized_probe(self):
        cfg = Config()
        # Probe larger than candidate area (page + 2*margin)
        page = PageState(cfg=cfg, probe_w_grid=200, probe_h_grid=200)
        page.ensure_valid_locations()
        assert len(page.valid_locations) == 0


class TestEdgeCoverage:
    """Tests for edge coverage tracking in grid units."""

    def test_edge_coverage_initially_empty(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        assert len(page.top_cov) == 0
        assert len(page.bottom_cov) == 0
        assert len(page.left_cov) == 0
        assert len(page.right_cov) == 0

    def test_update_edge_coverage(self):
        cfg = Config()
        page = PageState(cfg=cfg)

        # Rect at top-left corner touching live area edge
        outer = GridRect(0, 0, 10, 10)
        page.update_edge_coverage(outer)

        # Should cover part of top and left edges
        assert len(page.top_cov) > 0 or len(page.left_cov) > 0

    def test_edge_stats_returns_ratios(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        stats = page.edge_stats()
        assert "ratios" in stats
        assert "mean" in stats
        assert "min" in stats
        assert all(k in stats["ratios"] for k in ["top", "bottom", "left", "right"])


class TestConservativeProbeDims:
    """Tests for probe dimension helper functions."""

    def test_probe_dims_from_photos_empty(self):
        cfg = Config()
        w, h = _conservative_probe_outer_dims_from_photos(cfg, [])
        # Minimum outer = 2*margin + 1 = 3
        assert w == 3
        assert h == 3

    def test_probe_dims_from_placements_empty(self):
        cfg = Config()
        w, h = _conservative_probe_outer_dims_from_placements(cfg, [])
        assert w == 3
        assert h == 3

    def test_probe_dims_from_placements(self):
        cfg = Config()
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
        pl2 = Placement(
            photo_id=2,
            path="/test/2.jpg",
            face_count=0,
            outer=GridRect(0, 0, 15, 12),
            inner=GridRect(1, 1, 13, 10),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=130,
            occluded_area_est=0,
        )
        w, h = _conservative_probe_outer_dims_from_placements(cfg, [pl1, pl2])
        # Should return the absolute minimum dimension found (12) as a square
        assert w == 12
        assert h == 12

    def test_probe_dims_returns_ints(self):
        cfg = Config()
        w, h = _conservative_probe_outer_dims_from_photos(cfg, [])
        assert isinstance(w, int)
        assert isinstance(h, int)
        w, h = _conservative_probe_outer_dims_from_placements(cfg, [])
        assert isinstance(w, int)
        assert isinstance(h, int)


# Helper to create test photos
def make_test_photo(
    photo_id: int = 0,
    outer_w_grid: int = 20,
    outer_h_grid: int = 16,
    face_count: int = 0,
    face_rects_grid: list[GridRect] | None = None,
) -> Photo:
    """Create a Photo for testing with grid dimensions set."""
    photo = Photo(
        id=photo_id,
        path=f"/test/photo_{photo_id}.jpg",
        capture_dt=dt.datetime(2024, 1, 1, 12, 0, 0),
        day=dt.date(2024, 1, 1),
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


def _create_page_state(
    cfg: Config, probe_w_grid: int = 0, probe_h_grid: int = 0
) -> PageState:
    """Create a PageState for testing with specified probe dimensions."""
    return PageState(cfg=cfg, probe_w_grid=probe_w_grid, probe_h_grid=probe_h_grid)


class TestPlacementValid:
    """Tests for _placement_valid() function."""

    def test_valid_placement_at_origin(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        # Use a photo with a face so the standard 40% overlap rule applies
        # (faceless photos use stricter 8% rule, failing at origin)
        face = GridRect(5, 5, 4, 4)
        photo = make_test_photo(
            outer_w_grid=20, outer_h_grid=16, face_count=1, face_rects_grid=[face]
        )

        pl = _placement_valid(photo, page, 0, 0)
        assert pl is not None
        assert pl.outer.x == 0
        assert pl.outer.y == 0
        assert pl.outer.w == 20
        assert pl.outer.h == 16

    def test_valid_placement_returns_gridrect(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, 5, 5)
        assert pl is not None
        assert isinstance(pl.outer, GridRect)
        assert isinstance(pl.inner, GridRect)
        assert pl.inner.x == 5 + cfg.margin_grid
        assert pl.inner.y == 5 + cfg.margin_grid

    def test_invalid_placement_no_live_area_intersection(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, -100, -100)
        assert pl is None

    def test_invalid_placement_too_much_cropped(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, -18, -14)
        assert pl is None

    def test_placement_with_face_inside_page(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        face = GridRect(5, 5, 4, 4)
        photo = make_test_photo(
            outer_w_grid=20, outer_h_grid=16, face_count=1, face_rects_grid=[face]
        )

        pl = _placement_valid(photo, page, 10, 10)
        assert pl is not None
        assert len(pl.face_rects_page) == 1
        assert len(pl.face_safe_rects_page) == 1

    def test_placement_cannot_cover_existing_face_safe(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=10, probe_h_grid=10)

        existing = Placement(
            photo_id=0,
            path="/test/existing.jpg",
            face_count=1,
            outer=GridRect(10, 10, 20, 16),
            inner=GridRect(11, 11, 18, 14),
            face_rects_page=[GridRect(15, 15, 4, 4)],
            face_safe_rects_page=[GridRect(13, 13, 8, 8)],
            inner_area=252,
            occluded_area_est=0,
        )
        page.placements.append(existing)

        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        pl = _placement_valid(photo, page, 10, 10)
        assert pl is None


class TestCandidateScore:
    """Tests for _candidate_score() function."""

    def test_score_rewards_edge_coverage(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)

        # Corner placement touches two edges (top and left)
        outer_corner = GridRect(0, 0, 20, 16)
        score_corner = _candidate_score(make_test_photo(), page, outer_corner)

        # After placing the corner, the center should have lower edge gain
        # because it doesn't touch any edges
        page.update_edge_coverage(outer_corner)
        page.add_covered(outer_corner)

        # Placement in the middle of the page (not touching any edge of live area)
        # Live area is at (2,2) with size 52x40, so center is around (25, 20)
        outer_center = GridRect(25, 20, 20, 16)
        score_center = _candidate_score(make_test_photo(), page, outer_center)

        # Corner should have edge gain, center should not
        # But center may have more coverage gain if corner already covers some area
        # The key is that edge contribution is positive for corner
        assert score_corner > 0
        assert score_center >= 0

    def test_score_rewards_coverage_gain(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)

        outer1 = GridRect(5, 5, 20, 16)
        score1 = _candidate_score(make_test_photo(), page, outer1)

        page.add_covered(outer1)

        score2 = _candidate_score(make_test_photo(), page, outer1)

        assert score1 > score2

    def test_score_uses_grid_units(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        outer = GridRect(0, 0, 20, 16)

        score = _candidate_score(make_test_photo(), page, outer)
        assert isinstance(score, float)
        assert score > 0


class TestTryPlacePhoto:
    """Tests for try_place_photo() function."""

    def test_finds_valid_placement(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        rng = random.Random(42)

        pl = try_place_photo(photo, page, rng)
        assert pl is not None
        assert isinstance(pl.outer, GridRect)
        assert isinstance(pl.inner, GridRect)

    def test_returns_none_when_no_valid_locations(self):
        cfg = Config()
        # Probe so large it has no valid locations
        page = _create_page_state(cfg, probe_w_grid=100, probe_h_grid=100)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        rng = random.Random(42)

        pl = try_place_photo(photo, page, rng)
        assert pl is None

    def test_placement_coords_are_integers(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        rng = random.Random(42)

        pl = try_place_photo(photo, page, rng)
        assert pl is not None
        assert isinstance(pl.outer.x, int)
        assert isinstance(pl.outer.y, int)
        assert isinstance(pl.inner.x, int)
        assert isinstance(pl.inner.y, int)


class TestAddPlacementToPage:
    """Tests for add_placement_to_page() function."""

    def test_adds_placement_to_list(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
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
        assert len(page.placements) == 1
        assert page.placements[0] == pl

    def test_updates_edge_coverage(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)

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

        initial_top = interval_union_length(page.top_cov)
        initial_left = interval_union_length(page.left_cov)

        add_placement_to_page(page, pl)

        assert interval_union_length(page.top_cov) >= initial_top
        assert interval_union_length(page.left_cov) >= initial_left

    def test_updates_covered_cells(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)

        initial_covered = len(page.covered_cells)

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

        add_placement_to_page(page, pl)
        assert len(page.covered_cells) > initial_covered

    def test_marks_valid_locations_dirty(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        page.ensure_valid_locations()
        assert not page._valid_locations_dirty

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

        add_placement_to_page(page, pl)
        assert page._valid_locations_dirty

    def test_updates_occluded_area_for_existing(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)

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
        add_placement_to_page(page, pl1)

        pl2 = Placement(
            photo_id=2,
            path="/test/2.jpg",
            face_count=0,
            outer=GridRect(10, 8, 20, 16),
            inner=GridRect(11, 9, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )
        add_placement_to_page(page, pl2)

        assert pl1.occluded_area_est > 0


class TestEdgeCoverageTracking:
    """Tests for edge coverage interval tracking."""

    def test_edge_coverage_initially_empty(self):
        cfg = Config()
        page = _create_page_state(cfg, probe_w_grid=20, probe_h_grid=16)
        assert interval_union_length(page.top_cov) == 0
        assert interval_union_length(page.bottom_cov) == 0
        assert interval_union_length(page.left_cov) == 0
        assert interval_union_length(page.right_cov) == 0

    def test_edge_delta_for_new_interval(self):
        existing: list[tuple[int, int]] = []
        delta = interval_delta(existing, (0, 10))
        assert delta == 10

    def test_edge_delta_for_overlapping_interval(self):
        existing = [(0, 5)]
        delta = interval_delta(existing, (3, 10))
        assert delta == 5  # Only 5-10 is new

    def test_edge_delta_for_covered_interval(self):
        existing = [(0, 10)]
        delta = interval_delta(existing, (2, 8))
        assert delta == 0  # Fully covered
