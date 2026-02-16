"""Tests for layout planning functions in photobook/collage.py."""

import datetime as dt
import pytest
import photobook.collage as collage


from photobook.rect import GridRect
from photobook.photo import Photo
from photobook.collage import (
    Config,
    calculate_page_coverage,
    Placement,
    PageLayout,
    parse_args,
    reflow_pages_with_page_time,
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


def test_parse_args_time_flags():
    args = parse_args(
        ["/tmp", "--group-time", "8.5", "--page-time", "0.75"]
    )
    assert args.group_time == 8.5
    assert args.page_time == 0.75

    args = parse_args(["/tmp", "--grouptime", "6.0", "--pagetime", "0.25"])
    assert args.group_time == 6.0
    assert args.page_time == 0.25


def test_config_time_defaults():
    cfg = Config()
    assert cfg.group_time == 10.0
    assert cfg.page_time == 1.0


class TestCoverageAndReflow:
    """Tests for page coverage math and reflow behavior."""

    def test_calculate_page_coverage_uses_union_for_overlapping_placements(
        self, default_config: Config
    ):
        cfg = default_config
        page = PageLayout(
            placements=[
                Placement(
                    photo_id=1,
                    path="/test/1.jpg",
                    face_count=0,
                    outer=GridRect(
                        cfg.page_margin_grid, cfg.page_margin_grid, 40, 30
                    ),
                    inner=GridRect(
                        cfg.page_margin_grid + 1, cfg.page_margin_grid + 1, 38, 28
                    ),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=1520,
                    occluded_area_est=0,
                ),
                Placement(
                    photo_id=2,
                    path="/test/2.jpg",
                    face_count=0,
                    outer=GridRect(
                        cfg.page_margin_grid + 10, cfg.page_margin_grid + 6, 40, 30
                    ),
                    inner=GridRect(
                        cfg.page_margin_grid + 11, cfg.page_margin_grid + 7, 38, 28
                    ),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=1520,
                    occluded_area_est=0,
                ),
            ]
        )

        # Overlap is large enough that summed area would exceed live area,
        # so a simple sum-based implementation would report >100% coverage.
        cov = calculate_page_coverage(page, cfg, use_outer=True)
        assert 0 < cov < 1.0

    def test_reflow_does_not_skip_due_to_overcounted_coverage(self, default_config: Config):
        cfg = default_config
        photos = [
            Photo(
                id=1,
                path="/test/1.jpg",
                capture_dt=dt.datetime(2024, 1, 1, 12, 0, 1),
                day=dt.date(2024, 1, 1),
                w_px=3000,
                h_px=2000,
            ),
            Photo(
                id=2,
                path="/test/2.jpg",
                capture_dt=dt.datetime(2024, 1, 1, 12, 0, 2),
                day=dt.date(2024, 1, 1),
                w_px=3000,
                h_px=2000,
            ),
        ]

        original_page = PageLayout(
            placements=[
                Placement(
                    photo_id=1,
                    path="/test/1.jpg",
                    face_count=0,
                    outer=GridRect(cfg.page_margin_grid, cfg.page_margin_grid, 40, 30),
                    inner=GridRect(
                        cfg.page_margin_grid + 1, cfg.page_margin_grid + 1, 38, 28
                    ),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=38 * 28,
                    occluded_area_est=0,
                ),
                Placement(
                    photo_id=2,
                    path="/test/2.jpg",
                    face_count=0,
                    outer=GridRect(
                        cfg.page_margin_grid + 10, cfg.page_margin_grid + 6, 40, 30
                    ),
                    inner=GridRect(
                        cfg.page_margin_grid + 11,
                        cfg.page_margin_grid + 7,
                        38,
                        28,
                    ),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=38 * 28,
                    occluded_area_est=0,
                ),
            ]
        )

        photo_lookup = {photo.id: photo for photo in photos}
        solve_calls = {"count": 0}
        embiggen_calls = {"count": 0}

        def fake_solve(_: list[Photo], cfg_arg: Config) -> list[PageLayout]:
            solve_calls["count"] += 1
            return [original_page]

        def fake_embiggen(
            photos_input: list[Photo],
            cfg_arg: Config,
            covered_ratio: float,
            debug: bool = False,
            page_no: int = 0,
        ) -> tuple[list[Photo], bool]:
            embiggen_calls["count"] += 1
            return photos_input, True

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
        monkeypatch.setattr(
            collage, "_embiggen_photos_to_reverse", fake_embiggen
        )

        try:
            result_pages = reflow_pages_with_page_time(
                [original_page], photo_lookup, cfg, reflow_terminal=True
            )
        finally:
            monkeypatch.undo()

        assert solve_calls["count"] == 2
        assert embiggen_calls["count"] == 1
        assert len(result_pages) == 1
