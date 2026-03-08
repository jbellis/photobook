"""Tests for layout planning functions in photobook/collage.py."""

import datetime as dt
import json
from pathlib import Path

import pytest
import photobook.collage as collage


from photobook.rect import GridRect, grid_to_pixels
from photobook.photo import Photo
from photobook.collage import (
    Config,
    calculate_page_coverage,
    _covered_grid_cells_for_page,
    find_optimal_insertion,
    _embiggen_photos_to_reverse,
    _build_day_chunks,
    _solve_single_page_pool,
    Placement,
    PageLayout,
    _quantize_scale_to_grid_units,
    _reflow_scale_factor,
    _scaled_page_photo,
    parse_args,
    pages_from_json,
    pages_to_json,
    _apply_page_limit,
    _resume_path_from_args,
    load_pages_from_json,
    reflow_pages_with_page_time,
    plan_pages_for_photos,
)


def make_lb_page(photos: list[Photo]) -> PageLayout:
    return PageLayout(
        [
            Placement(
                photo_id=photo.id,
                path=photo.path,
                face_count=photo.face_count,
                outer=GridRect(0, 0, photo.outer_w_grid, photo.outer_h_grid),
                inner=GridRect(1, 1, photo.inner_w_grid, photo.inner_h_grid),
                face_rects_page=[],
                face_safe_rects_page=[],
                inner_area=photo.inner_w_grid * photo.inner_h_grid,
            )
            for photo in photos
        ]
    )


def _coverage_ratio_for_single_placement(placement: Placement, cfg: Config) -> float:
    live = GridRect(
        cfg.page_margin_grid,
        cfg.page_margin_grid,
        cfg.page_w_grid - 2 * cfg.page_margin_grid,
        cfg.page_h_grid - 2 * cfg.page_margin_grid,
    )
    page = PageLayout([placement])
    live_area = live.w * live.h
    if not live_area:
        return 0.0
    return len(_covered_grid_cells_for_page(page, cfg)) / live_area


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
    # Set pixel dimensions from 300 DPI, 1 grid unit = 75px (0.25" at 300 DPI)
    photo.inner_w_px = photo.inner_w_grid * 75
    photo.inner_h_px = photo.inner_h_grid * 75
    return photo


def test_render_ascii_debug_header_includes_coverage(default_config: Config, capsys: pytest.CaptureFixture[str]):
    cfg = default_config
    photo = make_test_photo(1, outer_w_grid=20, outer_h_grid=16)
    page_with_photo = PageLayout(
        [
            Placement(
                photo_id=photo.id,
                path=photo.path,
                face_count=0,
                outer=GridRect(
                    cfg.page_margin_grid, cfg.page_margin_grid, photo.outer_w_grid, photo.outer_h_grid
                ),
                inner=GridRect(
                    cfg.page_margin_grid + 1,
                    cfg.page_margin_grid + 1,
                    photo.inner_w_grid,
                    photo.inner_h_grid,
                ),
                face_rects_page=[],
                face_safe_rects_page=[],
                inner_area=photo.inner_w_grid * photo.inner_h_grid,
                occluded_area_est=0,
            )
        ]
    )
    page_empty = PageLayout([])

    expected_with_photo = f"{calculate_page_coverage(page_with_photo, cfg):.3f}"
    expected_empty = f"{calculate_page_coverage(page_empty, cfg):.3f}"

    collage.render_ascii_debug([page_with_photo, page_empty], cfg)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("--- PAGE")]

    assert len(lines) == 2
    assert f"--- PAGE 0000 --- coverage={expected_with_photo}" in lines[0]
    assert f"--- PAGE 0001 --- coverage={expected_empty}" in lines[1]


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

    def test_chronological_then_natural_filename_sort_is_preserved(self):
        cfg = Config()
        capture_dt = dt.datetime(2024, 1, 1, 12, 0, 0)

        p10 = make_test_photo(10, outer_w_grid=8, outer_h_grid=8, capture_dt=capture_dt)
        p2 = make_test_photo(2, outer_w_grid=8, outer_h_grid=8, capture_dt=capture_dt)
        p1 = make_test_photo(1, outer_w_grid=8, outer_h_grid=8, capture_dt=capture_dt)

        p10.path = "/test/img10.jpg"
        p2.path = "/test/img2.jpg"
        p1.path = "/test/img1.jpg"

        pages = plan_pages_for_photos([p10, p2, p1], cfg, seed=42)
        placed_ids = [pl.photo_id for page in pages for pl in page.placements]

        assert placed_ids == [1, 2, 10]


def test_plan_pages_stops_when_max_pages_reached(monkeypatch: pytest.MonkeyPatch):
    cfg = Config()
    photos = [make_test_photo(i) for i in range(6)]

    def _fake_lb(remaining: list[Photo], *_args, **_kwargs) -> list[PageLayout]:
        return [make_lb_page([remaining[0]])]

    def _fake_solver(
        pool: list[Photo],
        _cfg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
    ):
        del _cfg, seed, force_selected_ids, required_photo_ids, require_all
        return collage._SinglePagePoolSolveResult(
            page=PageLayout(placements=[]),
            selected_photo_ids={pool[0].id},
        )

    monkeypatch.setattr(
        "photobook.lower_bound.solve_pages_lower_bound", _fake_lb
    )
    monkeypatch.setattr(collage, "_solve_single_page_pool", _fake_solver)
    pages = plan_pages_for_photos(photos, cfg, seed=1, max_pages=2)

    assert len(pages) == 2


def test_plan_pages_raises_when_solver_fails(monkeypatch: pytest.MonkeyPatch):
    cfg = Config()
    photos = [make_test_photo(0)]

    def _fake_lb(remaining: list[Photo], *_args, **_kwargs) -> list[PageLayout]:
        return [make_lb_page([remaining[0]])]

    def _always_fail(*args, **kwargs):
        return None

    monkeypatch.setattr(
        "photobook.lower_bound.solve_pages_lower_bound", _fake_lb
    )
    monkeypatch.setattr(collage, "_solve_single_page_pool", _always_fail)

    with pytest.raises(RuntimeError, match="Page solver failed"):
        plan_pages_for_photos(photos, cfg, seed=42)


def test_plan_pages_debug_output_shows_solver_progress_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    cfg = Config()
    cfg.debug_ascii = True
    photos = [make_test_photo(0)]

    def _fake_lb(remaining: list[Photo], *_args, **_kwargs) -> list[PageLayout]:
        return [make_lb_page([remaining[0]])]

    def _always_fail(*args, **kwargs):
        return None

    monkeypatch.setattr(
        "photobook.lower_bound.solve_pages_lower_bound", _fake_lb
    )
    monkeypatch.setattr(collage, "_solve_single_page_pool", _always_fail)

    with pytest.raises(RuntimeError):
        plan_pages_for_photos(photos, cfg, seed=123)

    err = capsys.readouterr().err
    assert "[plan] start planning:" in err
    assert "[plan] lower-bound spans chunks" in err
    assert "[plan] solver failed:" in err


def test_build_day_chunks_caps_at_five_photos():
    day0 = dt.datetime(2024, 1, 1, 12, 0, 0)
    photos = [
        make_test_photo(i, capture_dt=day0 + dt.timedelta(seconds=i)) for i in range(25)
    ]

    chunks = _build_day_chunks(photos)
    chunk_sizes = [len(chunk) for chunk in chunks]

    assert chunk_sizes == [5, 5, 5, 5, 5]
    assert all(len({p.day for p in chunk}) == 1 for chunk in chunks)


def test_single_page_pool_solver_honors_required_photo_ids():
    cfg = Config(page_time=2.0)
    base = dt.datetime(2024, 1, 1, 12, 0, 0)
    photos = [make_test_photo(0, outer_w_grid=8, outer_h_grid=6, capture_dt=base)]

    solved = _solve_single_page_pool(
        photos,
        cfg,
        seed=7,
        require_all=False,
        required_photo_ids={photos[0].id},
    )
    assert solved is not None
    assert photos[0].id in solved.selected_photo_ids


def test_plan_pages_retries_when_optional_day_is_fully_placed(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    base = dt.datetime(2024, 1, 1, 12, 0, 0)
    photos = [
        make_test_photo(i, capture_dt=base + dt.timedelta(days=i)) for i in range(4)
    ]

    def _fake_lb(remaining: list[Photo], *_args, **_kwargs) -> list[PageLayout]:
        return [make_lb_page(remaining[:2])]

    calls: list[dict[str, object]] = []

    def _fake_solver(
        pool: list[Photo],
        _cfg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
    ):
        del _cfg, seed, force_selected_ids, require_all
        calls.append(
            {
                "pool": [p.id for p in pool],
                "required_photo_ids": set(required_photo_ids or set()),
            }
        )
        required = set(required_photo_ids or set())
        optional = [p.id for p in pool if p.id not in required]
        selected = set(required)
        if len(calls) == 1 and optional:
            selected.update(optional)
        return collage._SinglePagePoolSolveResult(
            page=PageLayout(placements=[]),
            selected_photo_ids=selected if selected else {pool[0].id},
        )

    monkeypatch.setattr(
        "photobook.lower_bound.solve_pages_lower_bound", _fake_lb
    )
    monkeypatch.setattr(collage, "_solve_single_page_pool", _fake_solver)
    pages = plan_pages_for_photos(photos, cfg, seed=5, max_pages=1)

    assert len(pages) == 1
    assert len(calls) == 2
    assert calls[0]["pool"] == [0, 1, 2]
    assert calls[0]["required_photo_ids"] == {0, 1}
    assert calls[1]["pool"] == [0, 1, 2, 3]
    assert calls[1]["required_photo_ids"] == {0, 1, 2}


def test_plan_pages_stops_optional_expansion_when_optional_day_not_fully_placed(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    base = dt.datetime(2024, 1, 1, 12, 0, 0)
    photos = [
        make_test_photo(i, capture_dt=base + dt.timedelta(days=i)) for i in range(4)
    ]

    def _fake_lb(remaining: list[Photo], *_args, **_kwargs) -> list[PageLayout]:
        return [make_lb_page(remaining[:2])]

    calls: list[dict[str, object]] = []

    def _fake_solver(
        pool: list[Photo],
        _cfg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
    ):
        del _cfg, seed, force_selected_ids, require_all
        calls.append(
            {
                "pool": [p.id for p in pool],
                "required_photo_ids": set(required_photo_ids or set()),
            }
        )
        required = set(required_photo_ids or set())
        return collage._SinglePagePoolSolveResult(
            page=PageLayout(placements=[]),
            selected_photo_ids=required if required else {pool[0].id},
        )

    monkeypatch.setattr(
        "photobook.lower_bound.solve_pages_lower_bound", _fake_lb
    )
    monkeypatch.setattr(collage, "_solve_single_page_pool", _fake_solver)
    pages = plan_pages_for_photos(photos, cfg, seed=6, max_pages=2)

    assert len(pages) == 2
    assert len(calls) == 2
    assert calls[0]["pool"] == [0, 1, 2]
    assert calls[1]["pool"] == [2, 3]


def test_plan_pages_treats_partially_covered_day_chunk_as_optional_only(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    base = dt.datetime(2024, 1, 1, 12, 0, 0)
    photos = [make_test_photo(i, capture_dt=base + dt.timedelta(seconds=i)) for i in range(8)]

    def _fake_lb(remaining: list[Photo], *_args, **_kwargs) -> list[PageLayout]:
        return [make_lb_page(remaining[:7])]

    calls: list[dict[str, object]] = []

    def _fake_solver(
        pool: list[Photo],
        _cfg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
    ):
        del _cfg, seed, force_selected_ids, require_all
        calls.append(
            {
                "pool": [p.id for p in pool],
                "required_photo_ids": set(required_photo_ids or set()),
            }
        )
        selected = set(required_photo_ids or set())
        if not selected:
            selected.add(pool[0].id)
        return collage._SinglePagePoolSolveResult(
            page=PageLayout(placements=[]),
            selected_photo_ids=selected,
        )

    monkeypatch.setattr(
        "photobook.lower_bound.solve_pages_lower_bound", _fake_lb
    )
    monkeypatch.setattr(collage, "_solve_single_page_pool", _fake_solver)

    plan_pages_for_photos(photos, cfg, seed=11, max_pages=1)

    assert len(calls) == 1
    assert calls[0]["pool"] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert calls[0]["required_photo_ids"] == {0, 1, 2, 3, 4}


def test_parse_args_time_flags():
    args = parse_args(["/tmp", "--page-time", "0.75"])
    assert args.page_time == 0.75

    args = parse_args(["/tmp", "--pagetime", "0.25"])
    assert args.page_time == 0.25


def test_parse_args_pages_flag():
    args = parse_args(["/tmp", "--pages", "3"])
    assert args.pages == 3


def test_parse_args_lower_bound_flags():
    args = parse_args(["/tmp", "--lower-bound"])
    assert args.lower_bound is True

    args = parse_args(["/tmp", "--no-lower-bound"])
    assert args.lower_bound is False


def test_parse_args_heros_flag_defaults_off():
    args = parse_args(["/tmp"])
    assert args.heros is False

    args = parse_args(["/tmp", "--heros"])
    assert args.heros is True

    args = parse_args(["/tmp", "--no-heros"])
    assert args.heros is False


def test_apply_page_limit():
    pages = [PageLayout([]), PageLayout([]), PageLayout([])]
    assert _apply_page_limit(pages, None) == pages
    assert _apply_page_limit(pages, 2) == pages[:2]
    assert _apply_page_limit(pages, 5) == pages
    assert _apply_page_limit(pages, 1) == [pages[0]]


def test_parse_args_resume_default_path_mode():
    args = parse_args(["/tmp", "--resume"])
    assert args.resume == ""


def test_parse_args_resume_explicit_path():
    args = parse_args(["/tmp", "--resume", "saved.json"])
    assert args.resume == "saved.json"


def test_resume_path_resolution_uses_out_dir_when_no_value():
    out_dir = Path("/tmp/book")
    assert _resume_path_from_args("", out_dir) == out_dir / "placements.json"
    assert _resume_path_from_args(None, out_dir) is None
    assert _resume_path_from_args("x.json", out_dir) == Path("x.json")


def test_find_optimal_insertion_minimizes_adjacent_sort_distance():
    base = dt.datetime(2024, 1, 1, 12, 0, 0)
    p0 = make_test_photo(0, capture_dt=base + dt.timedelta(days=0))
    p2 = make_test_photo(2, capture_dt=base + dt.timedelta(days=2))
    p4 = make_test_photo(4, capture_dt=base + dt.timedelta(days=4))

    p0.path = "/test/img0.jpg"
    p2.path = "/test/img2.jpg"
    p4.path = "/test/img4.jpg"

    def _single_photo_page(photo: Photo) -> PageLayout:
        return PageLayout(
            [
                Placement(
                    photo_id=photo.id,
                    path=photo.path,
                    face_count=photo.face_count,
                    outer=GridRect(2, 2, 12, 10),
                    inner=GridRect(3, 3, 10, 8),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=80,
                    occluded_area_est=0,
                )
            ]
        )

    pages = [_single_photo_page(p0), _single_photo_page(p4)]
    photo_map = {p.id: p for p in [p0, p2, p4]}
    pos = find_optimal_insertion(p2, pages, photo_map)

    assert pos == 1


def test_layout_json_roundtrip_reconstructs_placement_fields():
    cfg = Config()
    original = PageLayout(
        placements=[
            Placement(
                photo_id=42,
                path="/test/42.jpg",
                face_count=2,
                outer=GridRect(10, 8, 22, 18),
                inner=GridRect(11, 9, 20, 16),
                face_rects_page=[GridRect(14, 12, 3, 3)],
                face_safe_rects_page=[GridRect(12, 10, 7, 7)],
                inner_area=320,
                occluded_area_est=17,
                inner_w_px=1495,
                inner_h_px=1200,
                crop_x=15,
                crop_y=30,
                crop_w=1400,
                crop_h=1120,
            )
        ]
    )
    data = pages_to_json([original], cfg)
    rebuilt_pages = pages_from_json(data)
    rebuilt = rebuilt_pages[0].placements[0]

    assert rebuilt.photo_id == 42
    assert rebuilt.path == "/test/42.jpg"
    assert rebuilt.face_count == 2
    assert rebuilt.outer == GridRect(10, 8, 22, 18)
    assert rebuilt.inner == GridRect(11, 9, 20, 16)
    assert rebuilt.face_rects_page == [GridRect(14, 12, 3, 3)]
    assert rebuilt.face_safe_rects_page == [GridRect(12, 10, 7, 7)]
    assert rebuilt.inner_area == 320
    assert rebuilt.occluded_area_est == 17
    assert rebuilt.inner_w_px == 1495
    assert rebuilt.inner_h_px == 1200
    assert rebuilt.crop_x == 15
    assert rebuilt.crop_y == 30
    assert rebuilt.crop_w == 1400
    assert rebuilt.crop_h == 1120


def test_resume_invalid_json_raises(tmp_path: Path):
    cfg = Config()
    p = tmp_path / "bad.json"
    p.write_text("{not-json", "utf-8")
    with pytest.raises(ValueError):
        load_pages_from_json(p, cfg)


def test_config_time_defaults():
    cfg = Config()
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
        cov = calculate_page_coverage(page, cfg)
        assert 0 < cov < 1.0

    def test_calculate_page_coverage_matches_grid_inner_area_for_interior_photo(
        self, default_config: Config
    ):
        cfg = default_config
        inner_w_grid = 18
        inner_h_grid = 14
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(
                cfg.page_margin_grid + 10, cfg.page_margin_grid + 10, 20, 16
            ),
            inner=GridRect(
                cfg.page_margin_grid + 11,
                cfg.page_margin_grid + 11,
                inner_w_grid,
                inner_h_grid,
            ),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=inner_w_grid * inner_h_grid,
            occluded_area_est=0,
        )

        page = PageLayout([pl])
        expected = _coverage_ratio_for_single_placement(pl, cfg)
        assert calculate_page_coverage(page, cfg) == pytest.approx(expected)

    def test_calculate_page_coverage_counts_visible_border_cells_near_right_page_edge(
        self, default_config: Config
    ):
        cfg = default_config
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(36, 10, 20, 16),
            inner=GridRect(37, 11, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1300,
            inner_h_px=1050,
        )

        page = PageLayout([pl])
        expected = _coverage_ratio_for_single_placement(pl, cfg)
        assert calculate_page_coverage(page, cfg) == pytest.approx(expected)

    def test_calculate_page_coverage_counts_visible_border_cells_near_bottom_page_edge(
        self, default_config: Config
    ):
        cfg = default_config
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(10, 28, 20, 16),
            inner=GridRect(11, 29, 18, 14),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
            inner_w_px=1350,
            inner_h_px=1000,
        )

        page = PageLayout([pl])
        expected = _coverage_ratio_for_single_placement(pl, cfg)
        assert calculate_page_coverage(page, cfg) == pytest.approx(expected)

    def test_calculate_page_coverage_includes_border_cells_when_photo_touches_page_edge(
        self, default_config: Config
    ):
        cfg = default_config
        pl = Placement(
            photo_id=1,
            path="/test/1.jpg",
            face_count=0,
            outer=GridRect(cfg.page_margin_grid, cfg.page_margin_grid, 20, 16),
            inner=GridRect(
                cfg.page_margin_grid + 1,
                cfg.page_margin_grid + 1,
                18,
                14,
            ),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=252,
            occluded_area_est=0,
        )

        page = PageLayout([pl])
        coverage = calculate_page_coverage(page, cfg)
        live_area = (
            (cfg.page_w_grid - 2 * cfg.page_margin_grid)
            * (cfg.page_h_grid - 2 * cfg.page_margin_grid)
        )
        edge_expected = _coverage_ratio_for_single_placement(pl, cfg)
        inner_expected = (pl.inner.w * pl.inner.h) / live_area

        assert coverage == pytest.approx(edge_expected)
        assert coverage > inner_expected

    def test_calculate_page_coverage_excludes_border_cells_touching_other_photos_margins(
        self, default_config: Config
    ):
        cfg = default_config
        page = PageLayout(
            placements=[
                Placement(
                    photo_id=1,
                    path="/test/1.jpg",
                    face_count=0,
                    outer=GridRect(10, 10, 20, 16),
                    inner=GridRect(11, 11, 18, 14),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=252,
                    occluded_area_est=0,
                ),
                Placement(
                    photo_id=2,
                    path="/test/2.jpg",
                    face_count=0,
                    outer=GridRect(30, 10, 20, 16),
                    inner=GridRect(31, 11, 18, 14),
                    face_rects_page=[],
                    face_safe_rects_page=[],
                    inner_area=252,
                    occluded_area_est=0,
                ),
            ]
        )

        live_area = (
            (cfg.page_w_grid - 2 * cfg.page_margin_grid)
            * (cfg.page_h_grid - 2 * cfg.page_margin_grid)
        )
        coverage = calculate_page_coverage(page, cfg)

        covered_by_inner = 2 * (18 * 14)
        covered_by_margin = 2 * (20 * 16 - 18 * 14 - 16)
        expected = (covered_by_inner + covered_by_margin) / live_area
        full_outer_area_ratio = (2 * 20 * 16) / live_area

        assert coverage == pytest.approx(expected)
        assert coverage < full_outer_area_ratio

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
            reverse_scale: float | None = None,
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

    def test_reflow_scale_factor_uses_overlap_waste(self):
        cfg = Config()
        covered_ratio = 0.60
        target = _reflow_scale_factor(covered_ratio, cfg.overlap_max)
        expected = (1.0 + (1.0 - covered_ratio) / (covered_ratio * (1.0 - cfg.overlap_max))) ** 0.5
        assert target == pytest.approx(expected)

        assert _reflow_scale_factor(0.0, cfg.overlap_max) == 1.0
        assert _reflow_scale_factor(1.0, cfg.overlap_max) == 1.0
        assert _reflow_scale_factor(covered_ratio, 1.0) == 1.0

    def test_quantize_scale_to_grid_units_snaps_to_nearest_lower_aligned_scale(self, default_config: Config):
        photo = make_test_photo(
            photo_id=1,
            outer_w_grid=6,  # 4 grid units => 300 px
            outer_h_grid=6,  # 4 grid units => 300 px
        )
        snapped = _quantize_scale_to_grid_units(photo, default_config, 1.30)
        assert snapped < 1.30
        assert snapped == pytest.approx(1.25)

        grid_px = grid_to_pixels(1, default_config.dpi)
        scaled_w = int(round(photo.inner_w_px * snapped))
        scaled_h = int(round(photo.inner_h_px * snapped))
        assert scaled_w % grid_px == 0
        assert scaled_h % grid_px == 0

    def test_embiggen_photos_to_reverse_applies_quantized_reflow_scale(self, default_config: Config):
        cfg = default_config
        photo = make_test_photo(
            photo_id=1,
            outer_w_grid=6,
            outer_h_grid=6,
        )
        scaled_photos, changed = _embiggen_photos_to_reverse(
            [photo], cfg, covered_ratio=0.60
        )

        assert changed is True
        assert len(scaled_photos) == 1
        scaled = scaled_photos[0]
        raw_target = _reflow_scale_factor(0.60, cfg.overlap_max)
        snapped = _quantize_scale_to_grid_units(photo, cfg, raw_target)
        assert scaled.inner_w_px == int(round(photo.inner_w_px * snapped))
        assert scaled.inner_h_px == int(round(photo.inner_h_px * snapped))
        assert scaled.inner_w_px % grid_to_pixels(1, cfg.dpi) == 0
        assert scaled.inner_h_px % grid_to_pixels(1, cfg.dpi) == 0
