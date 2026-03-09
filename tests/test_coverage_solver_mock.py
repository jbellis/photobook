"""End-to-end coverage tests with mocked solver objects."""

from __future__ import annotations

from conftest import make_test_photo
import pytest
from photobook.rect import GridRect
from photobook.collage import (
    Config,
    PageLayout,
    Placement,
    calculate_page_coverage,
    reflow_pages_with_page_time,
)
from photobook import collage


def _iter_rect_cells(rect: GridRect) -> set[tuple[int, int]]:
    return {(x, y) for y in range(rect.y, rect.y2) for x in range(rect.x, rect.x2)}


def _manual_covered_grid_cells(page: PageLayout, cfg: Config) -> set[tuple[int, int]]:
    """Recompute coverage cells using the single definition for test parity checks."""
    live_rect = GridRect(
        cfg.page_margin_grid,
        cfg.page_margin_grid,
        cfg.page_w_grid - 2 * cfg.page_margin_grid,
        cfg.page_h_grid - 2 * cfg.page_margin_grid,
    )

    inner_cells: set[tuple[int, int]] = set()
    for pl in page.placements:
        inner = pl.inner.intersection(live_rect)
        if inner is not None:
            inner_cells.update(_iter_rect_cells(inner))

    margin_by_photo: dict[int, set[tuple[int, int]]] = {}
    for pl in page.placements:
        outer = pl.outer.intersection(live_rect)
        if outer is None:
            continue

        inner = pl.inner.intersection(live_rect)
        margin_cells = _iter_rect_cells(outer)
        if inner is not None:
            margin_cells.difference_update(_iter_rect_cells(inner))
        margin_by_photo[pl.photo_id] = margin_cells

    margin_owner: dict[tuple[int, int], int] = {}
    for photo_id, cells in margin_by_photo.items():
        for cell in cells:
            margin_owner[cell] = photo_id

    visible_margin: set[tuple[int, int]] = set()
    for photo_id, margin_cells in margin_by_photo.items():
        for x, y in margin_cells:
            if (
                x == live_rect.x
                or x == live_rect.x2 - 1
                or y == live_rect.y
                or y == live_rect.y2 - 1
            ):
                continue

            touches_inner = any(
                (x + dx, y + dy) in inner_cells
                for dx, dy in (
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                )
            )
            if not touches_inner:
                continue

            touches_other_margin = any(
                margin_owner.get((x + dx, y + dy), photo_id) != photo_id
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
            if touches_other_margin:
                continue

            visible_margin.add((x, y))

    return inner_cells | visible_margin


def _live_rect(cfg: Config) -> GridRect:
    return GridRect(
        cfg.page_margin_grid,
        cfg.page_margin_grid,
        cfg.page_w_grid - 2 * cfg.page_margin_grid,
        cfg.page_h_grid - 2 * cfg.page_margin_grid,
    )


def _live_area(cfg: Config) -> int:
    return _live_rect(cfg).area


def _coverage_ratio_for_page(page: PageLayout, cfg: Config) -> float:
    live_area = _live_area(cfg)
    if not live_area:
        return 0.0
    return len(_manual_covered_grid_cells(page, cfg)) / live_area


def _placement_for_photo(photo_id: int, outer: GridRect) -> Placement:
    inner = GridRect(outer.x + 1, outer.y + 1, outer.w - 2, outer.h - 2)
    return Placement(
        photo_id=photo_id,
        path=f"/mock/photo_{photo_id}.jpg",
        face_count=0,
        outer=outer,
        inner=inner,
        face_rects_page=[],
        face_safe_rects_page=[],
        inner_area=inner.w * inner.h,
        occluded_area_est=0,
    )


def _complex_page_layout() -> PageLayout:
    return PageLayout(
        placements=[
            _placement_for_photo(20, GridRect(10, 10, 20, 16)),
            _placement_for_photo(23, GridRect(30, 10, 20, 16)),
            _placement_for_photo(28, GridRect(10, 26, 20, 16)),
            _placement_for_photo(29, GridRect(36, 26, 20, 16)),
            _placement_for_photo(32, GridRect(0, 30, 20, 14)),
            _placement_for_photo(34, GridRect(44, 12, 12, 10)),
            _placement_for_photo(39, GridRect(44, 24, 12, 10)),
        ]
    )


def _simple_page_layout() -> PageLayout:
    return PageLayout(placements=[_placement_for_photo(20, GridRect(18, 16, 20, 16))])


def _make_page_for_photo_outer(
    photo_id: int, outer: GridRect
) -> PageLayout:
    return PageLayout([_placement_for_photo(photo_id, outer)])


def test_reflow_uses_single_coverage_definition_with_mocked_single_page_solver_simple_page(
    default_config: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = default_config
    mock_page = _simple_page_layout()

    photos = [
        make_test_photo(
            photo_id=pl.photo_id,
            outer_w_grid=pl.outer.w,
            outer_h_grid=pl.outer.h,
            path=pl.path,
        )
        for pl in mock_page.placements
    ]
    photo_lookup = {photo.id: photo for photo in photos}

    solver_calls = {"solve": 0, "embiggen": 0}
    captured_cover: dict[str, float] = {}

    def fake_solve(_page_photos: list, cfg_arg: Config) -> list[PageLayout]:
        solver_calls["solve"] += 1
        return [mock_page]

    def fake_embiggen(
        page_photos: list,
        cfg_arg: Config,
        covered_ratio: float,
        debug: bool = False,
        page_no: int = 0,
        reverse_scale: float | None = None,
        target_indices: set[int] | None = None,
    ) -> tuple[list, bool]:
        solver_calls["embiggen"] += 1
        captured_cover["ratio"] = covered_ratio
        return page_photos, False

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)

    result_pages = reflow_pages_with_page_time(
        [mock_page], photo_lookup, cfg, reflow_terminal=True
    )

    assert solver_calls["solve"] == 2
    assert solver_calls["embiggen"] == 1
    assert result_pages == [mock_page]
    expected = _coverage_ratio_for_page(mock_page, cfg)
    assert captured_cover["ratio"] == pytest.approx(expected)
    assert calculate_page_coverage(mock_page, cfg) == pytest.approx(expected)
    assert 0.0 < captured_cover["ratio"] < 1.0


def test_reflow_runs_two_rounds_for_incomplete_coverage(
    default_config: Config, monkeypatch: pytest.MonkeyPatch
):
    cfg = default_config
    first = _simple_page_layout()
    second = _make_page_for_photo_outer(
        20, GridRect(18, 10, 44, 34)
    )
    third = _make_page_for_photo_outer(
        20, GridRect(2, 2, 52, 40)
    )
    solved_layouts = [first, second, third]

    photos = [make_test_photo(photo_id=20, outer_w_grid=20, outer_h_grid=16)]
    photo_lookup = {photo.id: photo for photo in photos}

    counts = {"solve": 0, "embiggen": 0}
    coverages: list[float] = []

    def fake_solve(_page_photos: list, cfg_arg: Config) -> list[PageLayout]:
        idx = counts["solve"]
        counts["solve"] += 1
        return [solved_layouts[min(idx, len(solved_layouts) - 1)]]

    def fake_embiggen(
        page_photos: list,
        cfg_arg: Config,
        covered_ratio: float,
        debug: bool = False,
        page_no: int = 0,
        reverse_scale: float | None = None,
        target_indices: set[int] | None = None,
    ) -> tuple[list, bool]:
        counts["embiggen"] += 1
        coverages.append(covered_ratio)
        return page_photos, True

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)

    result_pages = reflow_pages_with_page_time([first], photo_lookup, cfg, reflow_terminal=True)

    assert counts["solve"] == 5
    assert counts["embiggen"] == 3
    assert len(coverages) == 3
    expected_base_cover = calculate_page_coverage(first, cfg)
    for observed in coverages:
        assert observed == pytest.approx(expected_base_cover)
    assert result_pages[0] == third
    assert calculate_page_coverage(result_pages[0], cfg) == pytest.approx(
        _coverage_ratio_for_page(third, cfg)
    )


def test_reflow_uses_single_coverage_definition_with_mocked_single_page_solver_complex_layout(
    default_config: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = default_config
    mock_page = _complex_page_layout()
    photos = [
        make_test_photo(
            photo_id=pl.photo_id,
            outer_w_grid=pl.outer.w,
            outer_h_grid=pl.outer.h,
            path=pl.path,
        )
        for pl in mock_page.placements
    ]
    photo_lookup = {photo.id: photo for photo in photos}

    solver_calls = {"solve": 0, "embiggen": 0}
    captured_cover: dict[str, float] = {}

    def fake_solve(_page_photos: list, cfg_arg: Config) -> list[PageLayout]:
        solver_calls["solve"] += 1
        return [mock_page]

    def fake_embiggen(
        page_photos: list,
        cfg_arg: Config,
        covered_ratio: float,
        debug: bool = False,
        page_no: int = 0,
        reverse_scale: float | None = None,
        target_indices: set[int] | None = None,
    ) -> tuple[list, bool]:
        solver_calls["embiggen"] += 1
        captured_cover["ratio"] = covered_ratio
        return page_photos, False

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)

    result_pages = reflow_pages_with_page_time(
        [mock_page], photo_lookup, cfg, reflow_terminal=True
    )

    assert solver_calls["solve"] == 2
    assert solver_calls["embiggen"] == 1
    assert result_pages == [mock_page]
    expected = _coverage_ratio_for_page(mock_page, cfg)
    assert captured_cover["ratio"] == pytest.approx(expected)
    assert calculate_page_coverage(mock_page, cfg) == pytest.approx(expected)
    assert 0.0 < captured_cover["ratio"] < 1.0


def test_reflow_debug_reports_two_round_coverage(
    default_config: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    cfg = default_config
    cfg.debug_ascii = True
    first = _simple_page_layout()
    second = _make_page_for_photo_outer(20, GridRect(18, 10, 44, 34))
    third = _make_page_for_photo_outer(20, GridRect(2, 2, 52, 40))
    solved_layouts = [first, second, third]

    photos = [make_test_photo(photo_id=20, outer_w_grid=20, outer_h_grid=16)]
    photo_lookup = {photo.id: photo for photo in photos}

    counts = {"solve": 0}

    def fake_solve(_page_photos: list, cfg_arg: Config) -> list[PageLayout]:
        idx = counts["solve"]
        counts["solve"] += 1
        return [solved_layouts[min(idx, len(solved_layouts) - 1)]]

    def fake_embiggen(
        page_photos: list,
        cfg_arg: Config,
        covered_ratio: float,
        debug: bool = False,
        page_no: int = 0,
        reverse_scale: float | None = None,
        target_indices: set[int] | None = None,
    ) -> tuple[list, bool]:
        return page_photos, True

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)

    reflow_pages_with_page_time([first], photo_lookup, cfg, reflow_terminal=True)
    out = capsys.readouterr().out

    assert counts["solve"] == 5
    assert "Page 1: reflow_iter loop start: fixed reverse_scale=" in out
    assert "Page 1: iter 1: solve=" in out
    assert f"Page 1: iter 1: solve={calculate_page_coverage(second, cfg):.3f}" in out
    assert f"Page 1: iter 2: solve={calculate_page_coverage(third, cfg):.3f}" in out
    assert f"Page 1: iter 3: solve={calculate_page_coverage(third, cfg):.3f}" in out
