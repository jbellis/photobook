"""Tests for rendering functions in photobook/collage.py."""

from photobook.rect import GridRect, grid_to_pixels
from photobook.collage import (
    Config,
    Placement,
    compute_render_offset,
)


class TestComputeRenderOffset:
    """Tests for compute_render_offset() function."""

    def test_no_boundary_returns_zero_offset(self):
        """Photo not at any page boundary should have zero offset."""
        cfg = Config()
        # Placement in the middle of the page (not touching any edge)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(10, 10, 20, 16),  # x2=30, y2=26, not at boundary
            inner=GridRect(11, 11, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1350,  # Actual pixel dimensions
            inner_h_px=1050,
        )

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=1350,
            actual_inner_h_px=1050,
            page_w_grid=cfg.page_w_grid,  # 56
            page_h_grid=cfg.page_h_grid,  # 44
            dpi=cfg.dpi,
        )

        assert offset_x == 0
        assert offset_y == 0

    def test_right_boundary_returns_positive_x_offset(self):
        """Photo at right boundary should have positive x offset."""
        cfg = Config()
        # Page is 56 grid units wide. Outer at x=36, w=20 means x2=56 (at boundary)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(38, 11, 18, 14),  # x2=56 = page_w_grid
            inner=GridRect(38, 11, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1300,  # Actual is smaller than grid-based (18 * 75 = 1350)
            inner_h_px=1050,
        )

        # Grid inner width in pixels: 18 * 0.25 * 300 = 1350
        grid_inner_w_px = grid_to_pixels(18, cfg.dpi)
        actual_inner_w_px = 1300

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=actual_inner_w_px,
            actual_inner_h_px=1050,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        # Offset should be the difference: grid_size - actual_size
        expected_offset_x = grid_inner_w_px - actual_inner_w_px
        assert offset_x == expected_offset_x
        assert offset_x == 50  # 1350 - 1300
        assert offset_y == 0

    def test_right_boundary_fractional_offset_for_half_grid(self):
        """Right boundary should preserve a half-grid offset when actual width is 0.5 grid short."""
        cfg = Config()
        one_grid_px = grid_to_pixels(1, cfg.dpi)
        actual_inner_w_px = grid_to_pixels(11, cfg.dpi) - 0.5 * one_grid_px

        # Outer is at the right boundary; 11-grid-unit inner snaps to 10.5 units actual
        pl = Placement(
            photo_id=2,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(45, 11, 11, 14),  # x2=56 (page right boundary)
            inner=GridRect(45, 11, 11, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=154,
            occluded_area_est=0,
            inner_w_px=actual_inner_w_px,
            inner_h_px=1050,
        )

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=actual_inner_w_px,
            actual_inner_h_px=1050,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        expected_offset_x = 0.5 * one_grid_px
        assert offset_x == expected_offset_x
        assert offset_x / one_grid_px == 0.5
        assert offset_y == 0

    def test_bottom_boundary_returns_positive_y_offset(self):
        """Photo at bottom boundary should have positive y offset."""
        cfg = Config()
        # Page is 44 grid units tall. Outer at y=28, h=16 means y2=44 (at boundary)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(11, 30, 18, 14),  # y2=44 = page_h_grid
            inner=GridRect(11, 30, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1350,
            inner_h_px=1000,  # Actual is smaller than grid-based (14 * 75 = 1050)
        )

        grid_inner_h_px = grid_to_pixels(14, cfg.dpi)
        actual_inner_h_px = 1000

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=1350,
            actual_inner_h_px=actual_inner_h_px,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        expected_offset_y = grid_inner_h_px - actual_inner_h_px
        assert offset_x == 0
        assert offset_y == expected_offset_y
        assert offset_y == 50  # 1050 - 1000

    def test_bottom_boundary_fractional_offset_for_half_grid(self):
        """Bottom boundary should preserve a half-grid offset when actual height is 0.5 grid short."""
        cfg = Config()
        one_grid_px = grid_to_pixels(1, cfg.dpi)
        actual_inner_h_px = grid_to_pixels(11, cfg.dpi) - 0.5 * one_grid_px

        pl = Placement(
            photo_id=3,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(10, 32, 16, 12),  # y2=44 (page bottom boundary)
            inner=GridRect(11, 33, 18, 11),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=198,
            occluded_area_est=0,
            inner_w_px=1350,
            inner_h_px=actual_inner_h_px,
        )

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=1350,
            actual_inner_h_px=actual_inner_h_px,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        expected_offset_y = 0.5 * one_grid_px
        assert offset_x == 0
        assert offset_y == expected_offset_y
        assert offset_y / one_grid_px == 0.5

    def test_corner_boundary_returns_both_offsets(self):
        """Photo at bottom-right corner should have both offsets."""
        cfg = Config()
        # Bottom-right corner: x2=56, y2=44
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(38, 30, 18, 14),  # x2=56, y2=44
            inner=GridRect(38, 30, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1300,
            inner_h_px=1000,
        )

        grid_inner_w_px = grid_to_pixels(18, cfg.dpi)
        grid_inner_h_px = grid_to_pixels(14, cfg.dpi)

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=1300,
            actual_inner_h_px=1000,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        assert offset_x == grid_inner_w_px - 1300  # 50
        assert offset_y == grid_inner_h_px - 1000  # 50

    def test_left_top_boundary_no_offset(self):
        """Photo at left/top boundary should have zero offset (grid-snap aligns)."""
        cfg = Config()
        # Top-left corner: x=0, y=0 (but outer starts at 0, not x2 at boundary)
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),  # At origin, not at right/bottom boundary
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1300,
            inner_h_px=1000,
        )

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=1300,
            actual_inner_h_px=1000,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        # Left/top doesn't need offset - grid snap already aligns
        assert offset_x == 0
        assert offset_y == 0

    def test_offset_magnitude_formula(self):
        """Test that offset magnitude equals (grid_size - actual_size)."""
        cfg = Config()
        # At right boundary
        inner_w_grid = 18
        actual_inner_w_px = 1280  # Arbitrary actual size

        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(38, 11, inner_w_grid, 14),  # x2=56 (right boundary)
            inner=GridRect(38, 11, inner_w_grid, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=inner_w_grid * 14,
            occluded_area_est=0,
            inner_w_px=actual_inner_w_px,
            inner_h_px=1050,
        )

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=actual_inner_w_px,
            actual_inner_h_px=1050,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        # Expected: (grid_bounding_box_size - actual_photo_size) in pixels
        # grid_bounding_box_size = inner_w_grid * 0.25 * dpi = 18 * 0.25 * 300 = 1350
        grid_size_px = grid_to_pixels(inner_w_grid, cfg.dpi)
        expected_offset = grid_size_px - actual_inner_w_px

        assert offset_x == expected_offset
        assert offset_x == 1350 - 1280  # 70

    def test_exact_fit_no_offset(self):
        """When actual size equals grid size, offset should be zero."""
        cfg = Config()
        inner_w_grid = 18
        inner_h_grid = 14
        # Actual size exactly matches grid size
        actual_w_px = grid_to_pixels(inner_w_grid, cfg.dpi)  # 1350
        actual_h_px = grid_to_pixels(inner_h_grid, cfg.dpi)  # 1050

        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(38, 30, inner_w_grid, inner_h_grid),  # Corner
            inner=GridRect(38, 30, inner_w_grid, inner_h_grid),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=inner_w_grid * inner_h_grid,
            occluded_area_est=0,
            inner_w_px=actual_w_px,
            inner_h_px=actual_h_px,
        )

        offset_x, offset_y = compute_render_offset(
            pl,
            actual_inner_w_px=actual_w_px,
            actual_inner_h_px=actual_h_px,
            page_w_grid=cfg.page_w_grid,
            page_h_grid=cfg.page_h_grid,
            dpi=cfg.dpi,
        )

        assert offset_x == 0
        assert offset_y == 0


class TestPlacementWithPixelDimensions:
    """Tests for Placement dataclass with inner_w_px and inner_h_px fields."""

    def test_placement_stores_pixel_dimensions(self):
        """Placement should store actual pixel dimensions."""
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1300,
            inner_h_px=1000,
        )

        assert pl.inner_w_px == 1300
        assert pl.inner_h_px == 1000

    def test_placement_default_pixel_dimensions(self):
        """Placement should default pixel dimensions to 0."""
        pl = Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )

        assert pl.inner_w_px == 0
        assert pl.inner_h_px == 0


class TestRenderDimensionCalculations:
    """Tests for dimension calculations in rendering."""

    def test_grid_to_pixels_conversion(self):
        """Verify grid_to_pixels conversion for rendering."""
        dpi = 300
        # 1 grid unit = 0.25 inches = 75 pixels at 300 DPI
        assert grid_to_pixels(1, dpi) == 75
        assert grid_to_pixels(18, dpi) == 1350
        assert grid_to_pixels(14, dpi) == 1050

    def test_page_dimensions_in_pixels(self):
        """Verify page dimensions convert correctly."""
        cfg = Config()
        # Page is 14" x 11" = 56 x 44 grid units
        page_w_px = grid_to_pixels(cfg.page_w_grid, cfg.dpi)
        page_h_px = grid_to_pixels(cfg.page_h_grid, cfg.dpi)

        # At 300 DPI: 14" * 300 = 4200, 11" * 300 = 3300
        assert page_w_px == 4200
        assert page_h_px == 3300
