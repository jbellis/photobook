"""Tests for Photo.populate_sizes() and grid unit conversions."""

import datetime as dt
from dataclasses import dataclass


from photobook.photo import Photo
from photobook.rect import GridRect, grid_to_inches, grid_to_pixels


from photobook.rect import inches_to_grid


@dataclass
class MockConfig:
    """Mock configuration for testing populate_sizes()."""

    page_w_in: float = 14.0
    page_h_in: float = 11.0
    dpi: int = 300
    margin_in: float = 0.25
    bleed_in: float = 0.5
    face_safe_in: float = 0.5
    scale: float = 1.0

    @property
    def margin_grid(self) -> int:
        return inches_to_grid(self.margin_in)

    @property
    def page_w_grid(self) -> int:
        return inches_to_grid(self.page_w_in)

    @property
    def page_h_grid(self) -> int:
        return inches_to_grid(self.page_h_in)


def make_photo(
    w_px: int = 3000,
    h_px: int = 2000,
    face_boxes_px: list[tuple[float, float, float, float]] | None = None,
) -> Photo:
    """Create a Photo instance for testing."""
    return Photo(
        id=0,
        path="/test/photo.jpg",
        capture_dt=dt.datetime(2024, 1, 1, 12, 0, 0),
        day=dt.date(2024, 1, 1),
        w_px=w_px,
        h_px=h_px,
        face_boxes_px=face_boxes_px or [],
    )


class TestPopulateSizesBasic:
    """Basic tests for populate_sizes()."""

    def test_no_faces_3_inch_short_side(self):
        """0 or 1 face -> 3 inch short side target."""
        photo = make_photo(w_px=3000, h_px=2000)  # landscape 3:2
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.face_count == 0
        # Short side (h) should be ~3 inches at 300 DPI = 900 px
        assert photo.inner_h_px == 900
        # Long side maintains aspect ratio: 900 * 1.5 = 1350
        assert photo.inner_w_px == 1350

    def test_two_faces_4_inch_short_side(self):
        """2 faces -> 4 inch short side target."""
        photo = make_photo(
            w_px=3000,
            h_px=2000,
            face_boxes_px=[
                (100, 100, 200, 200),
                (300, 100, 400, 200),
            ],
        )
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.face_count == 2
        # Short side should be ~4 inches at 300 DPI = 1200 px
        assert photo.inner_h_px == 1200

    def test_three_or_more_faces_5_inch_short_side(self):
        """3+ faces -> 5 inch short side target."""
        photo = make_photo(
            w_px=3000,
            h_px=2000,
            face_boxes_px=[
                (100, 100, 200, 200),
                (300, 100, 400, 200),
                (500, 100, 600, 200),
            ],
        )
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.face_count == 3
        # Short side should be ~5 inches at 300 DPI = 1500 px
        assert photo.inner_h_px == 1500

    def test_scale_factor_applied(self):
        """Scale factor reduces photo size but maintains proportions."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig(scale=0.5)
        photo.populate_sizes(cfg)

        # With scale=0.5, 3 inch becomes 1.5 inch = 450 px
        assert photo.inner_h_px == 450


class TestGridDimensions:
    """Tests for grid unit conversion."""

    def test_grid_dimensions_are_ceiling(self):
        """Grid dimensions should always be >= actual inch dimensions (ceiling)."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        # Actual inches from pixels
        actual_w_in = photo.inner_w_px / cfg.dpi
        actual_h_in = photo.inner_h_px / cfg.dpi

        # Grid inches (from grid units)
        grid_w_in = grid_to_inches(photo.inner_w_grid)
        grid_h_in = grid_to_inches(photo.inner_h_grid)

        # Grid dimensions should be >= actual (ceiling behavior)
        assert grid_w_in >= actual_w_in
        assert grid_h_in >= actual_h_in

        # But not too much larger (at most one grid unit = 0.25")
        assert grid_w_in - actual_w_in < 0.25
        assert grid_h_in - actual_h_in < 0.25

    def test_outer_is_inner_plus_margin_grid_units(self):
        """Outer dimensions match inner when layout border is disabled."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.outer_w_grid == photo.inner_w_grid
        assert photo.outer_h_grid == photo.inner_h_grid

    def test_outer_margin_is_half_inch(self):
        """Outer - inner is zero in planning geometry."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        margin_w = photo.outer_w_in - photo.inner_w_in
        margin_h = photo.outer_h_in - photo.inner_h_in

        assert abs(margin_w) < 0.001
        assert abs(margin_h) < 0.001

    def test_inch_properties_computed_from_grid(self):
        """The _in properties should return values computed from grid units."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        # Properties should match grid_to_inches conversion
        assert photo.inner_w_in == grid_to_inches(photo.inner_w_grid)
        assert photo.inner_h_in == grid_to_inches(photo.inner_h_grid)
        assert photo.outer_w_in == grid_to_inches(photo.outer_w_grid)
        assert photo.outer_h_in == grid_to_inches(photo.outer_h_grid)

    def test_minimum_grid_dimensions(self):
        """Grid dimensions should be at least 1."""
        # Tiny photo
        photo = make_photo(w_px=10, h_px=10)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.inner_w_grid >= 1
        assert photo.inner_h_grid >= 1
        assert photo.outer_w_grid >= 1


class TestFaceRectConversion:
    """Tests for face rect conversion to grid units."""

    def test_face_rects_converted_to_grid(self):
        """Face rects should be converted to GridRect."""
        photo = make_photo(
            w_px=3000,
            h_px=2000,
            face_boxes_px=[
                (300, 200, 600, 500),  # 300x300 px box
            ],
        )
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert len(photo.face_rects_grid) == 1
        assert isinstance(photo.face_rects_grid[0], GridRect)

    def test_face_rects_in_property_returns_rects(self):
        """face_rects_in property should return Rect objects."""
        photo = make_photo(
            w_px=3000,
            h_px=2000,
            face_boxes_px=[
                (300, 200, 600, 500),
            ],
        )
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        from photobook.rect import Rect

        face_rects = photo.face_rects_in
        assert len(face_rects) == 1
        assert isinstance(face_rects[0], Rect)

    def test_face_rect_grid_covers_inch_rect(self):
        """Grid face rect should fully cover the inch-based rect (ceiling)."""
        photo = make_photo(
            w_px=3000,
            h_px=2000,
            face_boxes_px=[
                (300, 200, 600, 500),
            ],
        )
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        grid_rect = photo.face_rects_grid[0]
        inch_rect = photo.face_rects_in[0]

        # Grid rect dimensions in inches should be >= original inch rect
        grid_w_in = grid_to_inches(grid_rect.w)
        grid_h_in = grid_to_inches(grid_rect.h)

        assert grid_w_in >= inch_rect.w - 0.001
        assert grid_h_in >= inch_rect.h - 0.001

    def test_multiple_face_rects(self):
        """Multiple faces should all be converted."""
        photo = make_photo(
            w_px=3000,
            h_px=2000,
            face_boxes_px=[
                (100, 100, 200, 200),
                (500, 100, 700, 300),
                (1000, 500, 1200, 800),
            ],
        )
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert len(photo.face_rects_grid) == 3
        assert len(photo.face_rects_in) == 3


class TestEdgeCases:
    """Tests for edge cases."""

    def test_extreme_landscape_aspect_ratio(self):
        """Very wide photos should be handled correctly."""
        photo = make_photo(w_px=10000, h_px=500)  # 20:1 aspect ratio
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.inner_w_grid <= cfg.page_w_grid
        assert photo.inner_h_grid >= 1
        assert photo.inner_w_px == grid_to_pixels(photo.inner_w_grid, cfg.dpi)
        assert photo.inner_h_px == grid_to_pixels(photo.inner_h_grid, cfg.dpi)

    def test_extreme_portrait_aspect_ratio(self):
        """Very tall photos should be handled correctly."""
        photo = make_photo(w_px=500, h_px=10000)  # 1:20 aspect ratio
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        assert photo.inner_h_grid <= cfg.page_h_grid
        assert photo.inner_w_grid >= 1
        assert photo.inner_w_px == grid_to_pixels(photo.inner_w_grid, cfg.dpi)
        assert photo.inner_h_px == grid_to_pixels(photo.inner_h_grid, cfg.dpi)

    def test_square_photo(self):
        """Square photos should remain square."""
        photo = make_photo(w_px=2000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        # Should remain roughly square
        assert abs(photo.inner_w_px - photo.inner_h_px) <= 1

    def test_no_upscaling(self):
        """Small photos should not be upscaled beyond original size."""
        # Photo with short side = 600px = 2 inches at 300 DPI
        # Target is 3 inches = 900px, but we don't upscale
        photo = make_photo(w_px=900, h_px=600)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        # Should not exceed original dimensions
        assert photo.inner_w_px <= 900
        assert photo.inner_h_px <= 600


class TestPixelDimensionsPreserved:
    """Tests that pixel dimensions are preserved for rendering."""

    def test_inner_px_is_actual_image_size(self):
        """inner_w_px and inner_h_px should be the actual render size."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        # inner_px values should be non-zero integers
        assert isinstance(photo.inner_w_px, int)
        assert isinstance(photo.inner_h_px, int)
        assert photo.inner_w_px > 0
        assert photo.inner_h_px > 0

    def test_px_and_grid_relationship(self):
        """Grid dimensions should bound pixel dimensions."""
        photo = make_photo(w_px=3000, h_px=2000)
        cfg = MockConfig()
        photo.populate_sizes(cfg)

        # Pixels to inches
        px_w_in = photo.inner_w_px / cfg.dpi
        px_h_in = photo.inner_h_px / cfg.dpi

        # Grid to inches (should be >= pixel inches)
        grid_w_in = grid_to_inches(photo.inner_w_grid)
        grid_h_in = grid_to_inches(photo.inner_h_grid)

        assert grid_w_in >= px_w_in - 0.001
        assert grid_h_in >= px_h_in - 0.001


class TestGridConstrainedCropping:
    """Tests for exact-fit crop selection against the optimizer grid."""

    def test_populate_sizes_matches_render_pixels_to_grid(self):
        photo = make_photo(w_px=1001, h_px=701)
        cfg = MockConfig()

        photo.populate_sizes(cfg)

        assert photo.inner_w_px == grid_to_pixels(photo.inner_w_grid, cfg.dpi)
        assert photo.inner_h_px == grid_to_pixels(photo.inner_h_grid, cfg.dpi)
        assert photo.crop_h > 0

    def test_prefers_short_axis_crop_away_from_blocked_edge(self):
        photo = make_photo(
            w_px=1000,
            h_px=700,
            face_boxes_px=[(420, 80, 520, 180)],
        )
        cfg = MockConfig()

        photo._apply_grid_constrained_size(cfg, 1000, 700)

        assert photo.crop_w == 1000
        assert photo.crop_h == 642
        assert photo.crop_y == 0
        assert photo.inner_w_px == grid_to_pixels(photo.inner_w_grid, cfg.dpi)
        assert photo.inner_h_px == grid_to_pixels(photo.inner_h_grid, cfg.dpi)

    def test_switches_to_long_axis_crop_when_both_short_edges_are_blocked(self):
        photo = make_photo(
            w_px=1000,
            h_px=700,
            face_boxes_px=[
                (420, 80, 520, 180),
                (420, 520, 520, 620),
            ],
        )
        cfg = MockConfig()

        photo._apply_grid_constrained_size(cfg, 1000, 700)

        assert photo.crop_h == 700
        assert photo.crop_w == 910
        assert photo.crop_x > 0
        assert photo.crop_x + photo.crop_w < photo.w_px
        assert photo.inner_w_px == grid_to_pixels(photo.inner_w_grid, cfg.dpi)
        assert photo.inner_h_px == grid_to_pixels(photo.inner_h_grid, cfg.dpi)

    def test_force_clips_edge_with_farthest_blocking_face_center(self):
        photo = make_photo(
            w_px=1000,
            h_px=700,
            face_boxes_px=[
                (300, 20, 400, 120),
                (300, 560, 400, 660),
                (100, 250, 200, 350),
                (780, 250, 880, 350),
            ],
        )
        cfg = MockConfig()

        photo._apply_grid_constrained_size(cfg, 1000, 700)

        assert photo.crop_h == 700
        assert photo.crop_w == 910
        assert photo.crop_x == 0
        assert photo.inner_w_px == grid_to_pixels(photo.inner_w_grid, cfg.dpi)
        assert photo.inner_h_px == grid_to_pixels(photo.inner_h_grid, cfg.dpi)
