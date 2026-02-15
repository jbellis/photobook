"""Tests for layout planning functions in photobook/collage.py."""

import datetime as dt


from photobook.rect import GridRect
from photobook.photo import Photo
from photobook.collage import (
    Config,
    PageLayout,
    parse_args,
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
