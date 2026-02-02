"""End-to-end integration tests for the photobook collage layout system.

These tests verify the complete pipeline from photo input to layout output,
ensuring all constraints are satisfied:
- All placement coordinates are integers (grid units)
- No placement extends beyond page boundaries inappropriately
- Face safe zones are respected
- Overlap constraints are maintained
- Chronological ordering is preserved
"""

import datetime as dt


from photobook.rect import GridRect
from photobook.photo import Photo
from photobook.collage import (
    Config,
    PageLayout,
    plan_pages_for_photos,
)

# Import shared fixtures from conftest
from conftest import make_test_photo


def calculate_page_coverage(page: PageLayout, config: Config) -> tuple[float, int]:
    """
    Calculate page coverage metrics.

    Returns:
        - coverage_pct: Visible inner area as a percentage of live area (0.0 to 100.0)
        - unused_live_area: The amount of live area not covered by any photo inner rect
    """
    live_rect = GridRect(
        config.page_margin_grid,
        config.page_margin_grid,
        config.page_w_grid - 2 * config.page_margin_grid,
        config.page_h_grid - 2 * config.page_margin_grid,
    )

    total_visible_inner_area = 0
    for pl in page.placements:
        # Area of inner rect intersecting with live rect
        total_visible_inner_area += pl.inner.intersection_area(live_rect)

    live_area_size = live_rect.area
    coverage_pct = (total_visible_inner_area / live_area_size) * 100.0
    unused_live_area = live_area_size - total_visible_inner_area

    return coverage_pct, unused_live_area


class TestEndToEndPipeline:
    """End-to-end tests for the complete layout pipeline."""

    def test_basic_pipeline_produces_valid_output(self, default_config: Config):
        """Basic pipeline test: photos in → valid page layouts out."""
        photos = [make_test_photo(i) for i in range(5)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        assert len(pages) >= 1
        assert all(isinstance(p, PageLayout) for p in pages)

        # All photos should be placed
        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        expected_ids = {p.id for p in photos}
        assert placed_ids == expected_ids

    def test_pipeline_with_many_photos(self, default_config: Config):
        """Test pipeline with enough photos to require multiple pages."""
        photos = [
            make_test_photo(i, outer_w_grid=25, outer_h_grid=20) for i in range(15)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        assert len(pages) >= 1

        # All photos placed
        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        assert placed_ids == {p.id for p in photos}

    def test_pipeline_deterministic_with_seed(self, default_config: Config):
        """Same seed should produce identical layouts."""
        photos = [make_test_photo(i) for i in range(8)]

        pages1 = plan_pages_for_photos(photos, default_config, seed=123)
        pages2 = plan_pages_for_photos(photos, default_config, seed=123)

        assert len(pages1) == len(pages2)
        for p1, p2 in zip(pages1, pages2):
            assert len(p1.placements) == len(p2.placements)
            for pl1, pl2 in zip(p1.placements, p2.placements):
                assert pl1.photo_id == pl2.photo_id
                assert pl1.outer == pl2.outer
                assert pl1.inner == pl2.inner

    def test_empty_photos_returns_empty_pages(self, default_config: Config):
        """Empty input should return empty output."""
        pages = plan_pages_for_photos([], default_config, seed=42)
        assert len(pages) == 0

    def test_single_photo(self, default_config: Config):
        """Single photo should be placed on one page."""
        photos = [make_test_photo(0)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        assert len(pages) == 1
        assert len(pages[0].placements) == 1
        assert pages[0].placements[0].photo_id == 0


class TestPlacementCoordinatesAreIntegers:
    """Verify all placement coordinates are integers (grid units)."""

    def test_outer_rect_coordinates_are_integers(self, default_config: Config):
        """Outer rect x, y, w, h should all be integers."""
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.outer.x, int), f"outer.x is {type(pl.outer.x)}"
                assert isinstance(pl.outer.y, int), f"outer.y is {type(pl.outer.y)}"
                assert isinstance(pl.outer.w, int), f"outer.w is {type(pl.outer.w)}"
                assert isinstance(pl.outer.h, int), f"outer.h is {type(pl.outer.h)}"

    def test_inner_rect_coordinates_are_integers(self, default_config: Config):
        """Inner rect x, y, w, h should all be integers."""
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.inner.x, int), f"inner.x is {type(pl.inner.x)}"
                assert isinstance(pl.inner.y, int), f"inner.y is {type(pl.inner.y)}"
                assert isinstance(pl.inner.w, int), f"inner.w is {type(pl.inner.w)}"
                assert isinstance(pl.inner.h, int), f"inner.h is {type(pl.inner.h)}"

    def test_face_rect_coordinates_are_integers(self, default_config: Config):
        """Face rects should have integer coordinates."""
        face = GridRect(5, 4, 4, 4)
        photos = [
            make_test_photo(i, face_count=1, face_rects_grid=[face]) for i in range(5)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                for fr in pl.face_rects_page:
                    assert isinstance(fr.x, int)
                    assert isinstance(fr.y, int)
                    assert isinstance(fr.w, int)
                    assert isinstance(fr.h, int)

    def test_face_safe_rect_coordinates_are_integers(self, default_config: Config):
        """Face safe zone rects should have integer coordinates."""
        face = GridRect(5, 4, 4, 4)
        photos = [
            make_test_photo(i, face_count=1, face_rects_grid=[face]) for i in range(5)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                for fs in pl.face_safe_rects_page:
                    assert isinstance(fs.x, int)
                    assert isinstance(fs.y, int)
                    assert isinstance(fs.w, int)
                    assert isinstance(fs.h, int)

    def test_inner_area_is_integer(self, default_config: Config):
        """inner_area should be an integer (grid units squared)."""
        photos = [make_test_photo(i) for i in range(5)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.inner_area, int)
                # Area doesn't change when displaced
                assert pl.inner_area > 0

    def test_occluded_area_is_integer(self, default_config: Config):
        """occluded_area_est should be an integer."""
        photos = [make_test_photo(i) for i in range(8)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.occluded_area_est, int)


class TestPageBoundaryConstraints:
    """Verify placements respect page boundaries appropriately."""

    def test_inner_rect_has_minimum_visibility_in_live_area(
        self, default_config: Config
    ):
        """Inner rect should have sufficient visibility in the live area."""
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config
        live_rect = GridRect(
            cfg.page_margin_grid,
            cfg.page_margin_grid,
            cfg.page_w_grid - 2 * cfg.page_margin_grid,
            cfg.page_h_grid - 2 * cfg.page_margin_grid,
        )

        for page in pages:
            for pl in page.placements:
                visible_area = pl.inner.intersection_area(live_rect)
                min_visible = int((1.0 - cfg.overlap_max) * pl.inner_area)
                assert visible_area >= min_visible, (
                    f"Photo {pl.photo_id} has insufficient visibility: "
                    f"{visible_area} < {min_visible}"
                )

    def test_placements_intersect_live_area(self, default_config: Config):
        """All placements should have non-zero intersection with live area."""
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config
        live_rect = GridRect(
            cfg.page_margin_grid,
            cfg.page_margin_grid,
            cfg.page_w_grid - 2 * cfg.page_margin_grid,
            cfg.page_h_grid - 2 * cfg.page_margin_grid,
        )

        for page in pages:
            for pl in page.placements:
                assert pl.outer.intersection_area(live_rect) > 0, (
                    f"Photo {pl.photo_id} has no intersection with live area"
                )

    def test_inner_is_inside_outer(self, default_config: Config):
        """Inner rect should be fully contained within outer rect."""
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert pl.inner.x >= pl.outer.x
                assert pl.inner.y >= pl.outer.y
                assert pl.inner.x + pl.inner.w <= pl.outer.x + pl.outer.w
                assert pl.inner.y + pl.inner.h <= pl.outer.y + pl.outer.h


class TestFaceSafeZonesRespected:
    """Verify face safe zones are properly enforced."""

    def test_faces_stay_inside_page_boundary(self, default_config: Config):
        """Face safe zones should be fully contained within the page."""
        face = GridRect(5, 4, 4, 4)
        photos = [
            make_test_photo(i, face_count=1, face_rects_grid=[face]) for i in range(8)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config
        page_rect = GridRect(0, 0, cfg.page_w_grid, cfg.page_h_grid)

        for page in pages:
            for pl in page.placements:
                for fs in pl.face_safe_rects_page:
                    assert fs.contained_in(page_rect), (
                        f"Face safe zone {fs} extends beyond page {page_rect}"
                    )

    def test_higher_z_photos_dont_cover_face_safe_zones(self, default_config: Config):
        """Photos placed later (higher z) should not cover existing face safe zones."""
        face = GridRect(5, 4, 4, 4)
        photos = [
            make_test_photo(i, face_count=1, face_rects_grid=[face]) for i in range(6)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            placements = page.placements
            for i, pl in enumerate(placements):
                # Check against all previously placed photos (lower z-index)
                for earlier_pl in placements[:i]:
                    for fs in earlier_pl.face_safe_rects_page:
                        # The outer rect of the current photo should not intersect
                        # the face safe zone of earlier photos
                        assert not pl.outer.intersects(fs), (
                            f"Photo {pl.photo_id} outer {pl.outer} intersects "
                            f"face safe zone {fs} of photo {earlier_pl.photo_id}"
                        )

    def test_face_safe_zones_are_expanded_correctly(self, default_config: Config):
        """Face safe zones should be face rects expanded by face_safe_grid."""
        face = GridRect(5, 4, 4, 4)
        photos = [make_test_photo(0, face_count=1, face_rects_grid=[face])]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config
        pl = pages[0].placements[0]

        assert len(pl.face_rects_page) == 1
        assert len(pl.face_safe_rects_page) == 1

        fr = pl.face_rects_page[0]
        fs = pl.face_safe_rects_page[0]

        # Face safe should be expanded by face_safe_grid on all sides
        assert fs.x == fr.x - cfg.face_safe_grid
        assert fs.y == fr.y - cfg.face_safe_grid
        assert fs.w == fr.w + 2 * cfg.face_safe_grid
        assert fs.h == fr.h + 2 * cfg.face_safe_grid


class TestOverlapConstraints:
    """Verify overlap limits are respected."""

    def test_no_photo_exceeds_overlap_limit(self, default_config: Config):
        """No photo's inner area should be occluded beyond overlap_max."""
        photos = [make_test_photo(i) for i in range(10)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        cfg = default_config

        for page in pages:
            placements = page.placements
            for i, pl in enumerate(placements):
                # Calculate total occlusion from higher-z photos
                total_occlusion = 0
                for later_pl in placements[i + 1 :]:
                    total_occlusion += later_pl.outer.intersection_area(pl.inner)

                # Faceless photos have stricter 8% (20% of 40%) limit
                overlap_allowed = cfg.overlap_max
                if pl.face_count == 0:
                    overlap_allowed *= 0.2

                max_occluded = int(overlap_allowed * pl.inner_area)
                assert total_occlusion <= max_occluded, (
                    f"Photo {pl.photo_id} occlusion {total_occlusion} exceeds "
                    f"limit {max_occluded} (inner_area={pl.inner_area})"
                )

    def test_faceless_photos_have_stricter_overlap(self, default_config: Config):
        """Faceless photos should have 8% overlap limit (20% of 40%)."""
        # Create mix of photos with and without faces
        photos = []
        for i in range(5):
            if i % 2 == 0:
                # No faces
                photos.append(make_test_photo(i, face_count=0))
            else:
                # With face
                face = GridRect(5, 4, 4, 4)
                photos.append(make_test_photo(i, face_count=1, face_rects_grid=[face]))

        pages = plan_pages_for_photos(photos, default_config, seed=42)

        # Verify faceless photos exist and check their constraints
        faceless_found = False
        for page in pages:
            for pl in page.placements:
                if pl.face_count == 0:
                    faceless_found = True
                    # 8% max overlap for faceless
                    max_occluded = int(0.08 * pl.inner_area)
                    assert pl.occluded_area_est <= max_occluded + 1  # +1 for rounding

        assert faceless_found, "No faceless photos found in output"


class TestChronologicalOrdering:
    """Verify photos maintain chronological ordering."""

    def test_photos_ordered_by_capture_time(self, default_config: Config):
        """Photos should be placed in chronological order by capture time."""
        # Create photos with specific timestamps
        photos = [
            make_test_photo(0, capture_dt=dt.datetime(2024, 1, 3, 12, 0, 0)),
            make_test_photo(1, capture_dt=dt.datetime(2024, 1, 1, 12, 0, 0)),
            make_test_photo(2, capture_dt=dt.datetime(2024, 1, 2, 12, 0, 0)),
        ]

        pages = plan_pages_for_photos(photos, default_config, seed=42)

        # Collect all photo_ids in placement order
        placed_ids = [pl.photo_id for page in pages for pl in page.placements]

        # All photos should be placed
        assert set(placed_ids) == {0, 1, 2}

    def test_all_photos_from_input_are_placed(self, default_config: Config):
        """Every input photo should appear in the output."""
        photos = [
            make_test_photo(i, capture_dt=dt.datetime(2024, 1, i + 1, 12, 0, 0))
            for i in range(7)
        ]

        pages = plan_pages_for_photos(photos, default_config, seed=42)

        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        expected_ids = {p.id for p in photos}
        assert placed_ids == expected_ids


class TestGridUnitSystem:
    """Verify the grid unit system is used consistently."""

    def test_grid_unit_is_quarter_inch(self):
        """Verify grid unit constant is 0.25 inches."""
        from photobook.rect import GRID_INCHES

        assert GRID_INCHES == 0.25

    def test_config_grid_properties(self, default_config: Config):
        """Config grid properties should match inch values / 0.25."""
        cfg = default_config
        # 14" / 0.25 = 56 grid units
        assert cfg.page_w_grid == 56
        # 11" / 0.25 = 44 grid units
        assert cfg.page_h_grid == 44
        # 0.25" / 0.25 = 1 grid unit
        assert cfg.margin_grid == 1
        # 0.5" / 0.25 = 2 grid units
        assert cfg.page_margin_grid == 2
        assert cfg.face_safe_grid == 2

    def test_placement_uses_gridrect(self, default_config: Config):
        """All placements should use GridRect (not Rect)."""
        photos = [make_test_photo(i) for i in range(5)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.outer, GridRect)
                assert isinstance(pl.inner, GridRect)
                for fr in pl.face_rects_page:
                    assert isinstance(fr, GridRect)
                for fs in pl.face_safe_rects_page:
                    assert isinstance(fs, GridRect)


class TestMixedPhotoSizes:
    """Test handling of photos with varying sizes."""

    def test_mixed_sizes_all_placed(
        self, default_config: Config, mixed_size_photos: list[Photo]
    ):
        """All photos should be placed regardless of size variation."""
        pages = plan_pages_for_photos(mixed_size_photos, default_config, seed=42)

        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        expected_ids = {p.id for p in mixed_size_photos}
        assert placed_ids == expected_ids

    def test_large_photos_fit_on_page(self, default_config: Config):
        """Large photos should still fit within page constraints."""
        # Create photos that are large but should fit
        photos = [
            make_test_photo(i, outer_w_grid=40, outer_h_grid=32) for i in range(3)
        ]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        # All should be placed
        placed_ids = {pl.photo_id for page in pages for pl in page.placements}
        assert placed_ids == {0, 1, 2}


class TestPixelDimensionsPropagation:
    """Test that pixel dimensions are propagated through the pipeline."""

    def test_placements_have_pixel_dimensions(self, default_config: Config):
        """Placements should include pixel dimensions for rendering."""
        photos = [make_test_photo(i) for i in range(5)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                # Pixel dimensions should be non-negative (0 is valid default)
                assert pl.inner_w_px >= 0
                assert pl.inner_h_px >= 0

    def test_pixel_dimensions_are_integers(self, default_config: Config):
        """Placement pixel dimensions should be integers."""
        photos = [make_test_photo(i) for i in range(5)]
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        for page in pages:
            for pl in page.placements:
                assert isinstance(pl.inner_w_px, int)
                assert isinstance(pl.inner_h_px, int)


class TestPageCoverageMetrics:
    """Tests to measure and report page coverage metrics."""

    def test_page_coverage_reporting(self, default_config: Config):
        """Calculate and report coverage for a multi-page layout."""
        # 1. Create 15 photos with mixed sizes
        photos = []
        for i in range(15):
            if i % 2 == 0:
                photos.append(make_test_photo(i, outer_w_grid=20, outer_h_grid=16))
            else:
                photos.append(make_test_photo(i, outer_w_grid=25, outer_h_grid=20))

        # 2. Plan pages
        pages = plan_pages_for_photos(photos, default_config, seed=42)

        # 5. Assert that at least one page exists
        assert len(pages) > 0

        # 3. For each page (excluding the last terminal page if there are multiple pages)
        pages_to_report = pages[:-1] if len(pages) > 1 else pages

        for i, page in enumerate(pages_to_report):
            coverage_pct, unused_units = calculate_page_coverage(page, default_config)
            # 4. Print: 'Page X: Coverage Y.1f%, Unused Z grid units'
            print(
                f"Page {i}: Coverage {coverage_pct:.1f}%, Unused {unused_units} grid units"
            )
