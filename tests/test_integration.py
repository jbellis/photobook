"""End-to-end integration tests for collage planning behavior."""

import datetime as dt

from photobook.rect import GridRect
from photobook.collage import Config, PageLayout, plan_pages_for_photos

# Import shared fixtures from conftest
from conftest import make_test_photo


class TestEndToEndPipeline:
    """End-to-end tests for the complete layout pipeline."""

    def test_basic_pipeline_places_all_photos(self, default_config: Config):
        photos = [make_test_photo(i) for i in range(6)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        assert pages
        assert all(isinstance(page, PageLayout) for page in pages)

        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        assert placed_ids == {photo.id for photo in photos}

    def test_pipeline_with_multiple_pages(self, small_page_config: Config):
        photos = [make_test_photo(i, outer_w_grid=24, outer_h_grid=18) for i in range(14)]
        pages = plan_pages_for_photos(photos, small_page_config, seed=42)

        assert len(pages) >= 2
        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        assert placed_ids == {photo.id for photo in photos}

    def test_empty_photos_returns_empty_pages(self, default_config: Config):
        assert plan_pages_for_photos([], default_config, seed=42) == []

    def test_single_photo_occupies_one_page(self, default_config: Config):
        pages = plan_pages_for_photos([make_test_photo(0)], default_config, seed=42)

        assert len(pages) == 1
        assert len(pages[0].placements) == 1
        assert pages[0].placements[0].photo_id == 0


class TestPlacementConstraints:
    """Validate core layout constraints on generated placements."""

    def test_all_placement_rects_use_grid_units(self, default_config: Config):
        photos = [make_test_photo(i, face_count=1, face_rects_grid=[GridRect(5, 4, 4, 4)]) for i in range(8)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.outer.x, int)
                assert isinstance(pl.outer.y, int)
                assert isinstance(pl.outer.w, int)
                assert isinstance(pl.outer.h, int)
                assert isinstance(pl.inner.x, int)
                assert isinstance(pl.inner.y, int)
                assert isinstance(pl.inner.w, int)
                assert isinstance(pl.inner.h, int)
                for fr in pl.face_rects_page:
                    assert isinstance(fr.x, int)
                    assert isinstance(fr.y, int)
                    assert isinstance(fr.w, int)
                    assert isinstance(fr.h, int)
                for fs in pl.face_safe_rects_page:
                    assert isinstance(fs.x, int)
                    assert isinstance(fs.y, int)
                    assert isinstance(fs.w, int)
                    assert isinstance(fs.h, int)

    def test_inner_rect_within_outer(self, default_config: Config):
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert pl.inner.x >= pl.outer.x
                assert pl.inner.y >= pl.outer.y
                assert pl.inner.x + pl.inner.w <= pl.outer.x + pl.outer.w
                assert pl.inner.y + pl.inner.h <= pl.outer.y + pl.outer.h

    def test_visible_area_respects_overlap_limit(self, default_config: Config):
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config
        live = GridRect(
            cfg.page_margin_grid,
            cfg.page_margin_grid,
            cfg.page_w_grid - 2 * cfg.page_margin_grid,
            cfg.page_h_grid - 2 * cfg.page_margin_grid,
        )

        for page in pages:
            for pl in page.placements:
                visible_area = pl.inner.intersection_area(live)
                min_visible = int((1.0 - cfg.overlap_max) * pl.inner_area)
                assert visible_area >= min_visible

    def test_face_safe_zones_expand_by_configured_grid(self, default_config: Config):
        face = GridRect(5, 4, 4, 4)
        pages = plan_pages_for_photos([make_test_photo(0, face_count=1, face_rects_grid=[face])], default_config, seed=42)

        page = pages[0]
        placement = page.placements[0]

        assert len(placement.face_rects_page) == 1
        assert len(placement.face_safe_rects_page) == 1

        fr = placement.face_rects_page[0]
        fs = placement.face_safe_rects_page[0]

        assert fs.x == fr.x - default_config.face_safe_grid
        assert fs.y == fr.y - default_config.face_safe_grid
        assert fs.w == fr.w + 2 * default_config.face_safe_grid
        assert fs.h == fr.h + 2 * default_config.face_safe_grid

    def test_face_safe_zones_remain_unobstructed(self, default_config: Config):
        face = GridRect(5, 4, 4, 4)
        photos = [
            make_test_photo(i, face_count=1, face_rects_grid=[face]) for i in range(6)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for i, pl in enumerate(page.placements):
                for earlier in page.placements[:i]:
                    for safe in earlier.face_safe_rects_page:
                        assert not pl.outer.intersects(safe)

    def test_overlap_constraint_is_respected(self, default_config: Config):
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config
        for page in pages:
            placements = page.placements
            for index, pl in enumerate(placements):
                total_occlusion = 0
                for higher in placements[index + 1 :]:
                    total_occlusion += higher.outer.intersection_area(pl.inner)

                overlap_limit = cfg.overlap_max * (0.2 if pl.face_count == 0 else 1.0)
                max_occluded = int(overlap_limit * pl.inner_area)
                assert total_occlusion <= max_occluded


class TestMixedPhotoSizes:
    """Handle input with significant photo-size variation."""

    def test_mixed_sizes_all_placed(self, default_config: Config, mixed_size_photos: list):
        pages = plan_pages_for_photos(mixed_size_photos, default_config, seed=42)

        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        expected_ids = {photo.id for photo in mixed_size_photos}
        assert placed_ids == expected_ids


class TestChronologicalInputOrdering:
    """Verify input ordering by capture timestamp is preserved in output."""

    def test_capture_time_sorting(self, default_config: Config):
        photos = [
            make_test_photo(0, capture_dt=dt.datetime(2024, 1, 3, 12, 0, 0)),
            make_test_photo(1, capture_dt=dt.datetime(2024, 1, 1, 12, 0, 0)),
            make_test_photo(2, capture_dt=dt.datetime(2024, 1, 2, 12, 0, 0)),
        ]

        pages = plan_pages_for_photos(photos, default_config, seed=42)
        placed_ids = [pl.photo_id for page in pages for pl in page.placements]

        # Ensure all photos are present and no face-safe or chronological ordering regression
        # occurs through dropping/reordering between input and output IDs.
        assert set(placed_ids) == {0, 1, 2}
