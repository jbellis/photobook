"""Tests for Placement and PageState with integer grid coordinates."""

import datetime as dt

from photobook.rect import GridRect
from photobook.photo import Photo
from photobook.collage import (
    Config,
    Placement,
    PageState,
    _placement_valid,
    add_placement_to_page,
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
        # Layout border is disabled in planning.
        assert cfg.margin_grid == 0

    def test_page_margin_grid(self):
        cfg = Config()
        # 0.5" = 2 grid units
        assert cfg.page_margin_grid == 2

    def test_face_safe_grid(self):
        cfg = Config()
        # 0.25" = 1 grid unit
        assert cfg.face_safe_grid == 1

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
        )
        assert len(pl.face_rects_page) == 1
        assert len(pl.face_safe_rects_page) == 1
        assert isinstance(pl.face_rects_page[0], GridRect)
        assert isinstance(pl.face_safe_rects_page[0], GridRect)

    def test_placement_inner_area_is_int(self):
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
        )
        assert isinstance(pl.inner_area, int)
        assert pl.inner_area == 64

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


class TestPlacementValid:
    """Tests for _placement_valid() function."""

    def test_valid_placement_at_origin(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        # Use a photo with a face so the standard 40% overlap rule applies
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
        page = PageState(cfg=cfg)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, 5, 5)
        assert pl is not None
        assert isinstance(pl.outer, GridRect)
        assert isinstance(pl.inner, GridRect)
        assert pl.inner.x == 5 + cfg.margin_grid
        assert pl.inner.y == 5 + cfg.margin_grid

    def test_invalid_placement_no_live_area_intersection(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, -100, -100)
        assert pl is None

    def test_invalid_placement_too_much_cropped(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, -18, -14)
        assert pl is None

    def test_placement_with_face_inside_page(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        face = GridRect(5, 5, 4, 4)
        photo = make_test_photo(
            outer_w_grid=20, outer_h_grid=16, face_count=1, face_rects_grid=[face]
        )

        pl = _placement_valid(photo, page, 10, 10)
        assert pl is not None
        assert len(pl.face_rects_page) == 1
        assert len(pl.face_safe_rects_page) == 1

    def test_placement_can_touch_top_of_live_area_with_face(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        face = GridRect(5, 5, 4, 4)
        photo = make_test_photo(
            outer_w_grid=20, outer_h_grid=16, face_count=1, face_rects_grid=[face]
        )

        pl = _placement_valid(photo, page, cfg.page_margin_grid, -cfg.margin_grid)

        assert pl is not None
        assert pl.outer.y == -cfg.margin_grid
        assert pl.inner.y == 0

    def test_faceless_photo_can_touch_top_of_live_area(self):
        cfg = Config(crop_max=0.25)
        page = PageState(cfg=cfg)
        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)

        pl = _placement_valid(photo, page, cfg.page_margin_grid, -cfg.margin_grid)

        assert pl is not None

    def test_placement_cannot_cover_existing_face_safe(self):
        cfg = Config()
        page = PageState(cfg=cfg)

        existing = Placement(
            photo_id=0,
            path="/test/existing.jpg",
            face_count=1,
            outer=GridRect(10, 10, 20, 16),
            inner=GridRect(11, 11, 18, 14),
            face_rects_page=[GridRect(15, 15, 4, 4)],
            face_safe_rects_page=[GridRect(13, 13, 8, 8)],
            inner_area=252,
        )
        page.placements.append(existing)

        photo = make_test_photo(outer_w_grid=20, outer_h_grid=16)
        pl = _placement_valid(photo, page, 10, 10)
        assert pl is None

    def test_placement_rejects_overlap_into_protected_core(self):
        cfg = Config(crop_max=0.25)
        page = PageState(cfg=cfg)

        lower = make_test_photo(
            photo_id=1,
            outer_w_grid=20,
            outer_h_grid=16,
        )
        lower_pl = _placement_valid(lower, page, 10, 10)
        assert lower_pl is not None
        add_placement_to_page(page, lower_pl)

        upper = make_test_photo(
            photo_id=2,
            outer_w_grid=8,
            outer_h_grid=16,
        )
        rejected = _placement_valid(upper, page, 12, 10, return_reason=True)

        assert isinstance(rejected, tuple)
        assert "protected rect" in rejected[1]


class TestAddPlacementToPage:
    """Tests for add_placement_to_page() function."""

    def test_adds_placement_to_list(self):
        cfg = Config()
        page = PageState(cfg=cfg)
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(0, 0, 20, 16),
            inner=GridRect(1, 1, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
        )

        add_placement_to_page(page, pl)
        assert len(page.placements) == 1
        assert page.placements[0] == pl

    def test_add_placement_keeps_existing_order(self):
        cfg = Config()
        page = PageState(cfg=cfg)

        lower = make_test_photo(
            photo_id=1,
            outer_w_grid=20,
            outer_h_grid=16,
        )
        upper = make_test_photo(
            photo_id=2,
            outer_w_grid=8,
            outer_h_grid=16,
        )

        lower_pl = _placement_valid(lower, page, 10, 10)
        assert lower_pl is not None
        add_placement_to_page(page, lower_pl)

        upper_pl = _placement_valid(upper, page, 6, 10)
        assert upper_pl is not None
        add_placement_to_page(page, upper_pl)

        assert [pl.photo_id for pl in page.placements] == [1, 2]
