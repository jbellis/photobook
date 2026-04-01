"""Tests for layout planning functions in photobook/collage.py."""

import datetime as dt
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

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
    Placement,
    PageLayout,
    _quantize_scale_to_grid_units,
    _reflow_scale_factor,
    _scaled_page_photo,
    parse_args,
    pages_from_json,
    pages_to_json,
    _apply_page_limit,
    _resume_artifact_dir_from_args,
    load_pages_from_json,
    load_final_pages_from_jsonl,
    load_plan_pages_from_jsonl,
    reflow_pages_with_page_time,
    plan_pages_for_photos,
    _initialize_jsonl_artifact,
    _append_jsonl_complete,
    append_plan_page_jsonl,
    append_final_page_jsonl,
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


def write_plan_jsonl(
    path: Path,
    cfg: Config,
    pages: list[PageLayout],
    *,
    complete: bool = True,
    stage_page_time: float = 12.0,
) -> None:
    _initialize_jsonl_artifact(
        path,
        kind="plan",
        cfg=cfg,
        stage_page_time=stage_page_time,
    )
    for idx, page in enumerate(pages):
        append_plan_page_jsonl(path, page, idx)
    if complete:
        _append_jsonl_complete(path, page_count=len(pages))


def write_final_jsonl(
    path: Path,
    cfg: Config,
    pages: list[PageLayout],
    *,
    complete: bool = True,
    stage_page_time: float = 1.0,
) -> None:
    _initialize_jsonl_artifact(
        path,
        kind="final",
        cfg=cfg,
        stage_page_time=stage_page_time,
    )
    for idx, page in enumerate(pages):
        append_final_page_jsonl(path, page, idx)
    if complete:
        _append_jsonl_complete(path, page_count=len(pages))


def test_load_plan_pages_from_jsonl_reads_placements(tmp_path: Path) -> None:
    cfg = Config()
    photo = make_test_photo(1)
    page = make_lb_page([photo])
    path = tmp_path / "plan.jsonl"

    write_plan_jsonl(path, cfg, [page])

    pages, complete, _ = load_plan_pages_from_jsonl(path, Config())

    assert complete is True
    assert len(pages) == 1
    assert [pl.photo_id for pl in pages[0].placements] == [photo.id]
    assert pages[0].placements[0].outer == page.placements[0].outer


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


def grown_test_photo(photo: Photo, dw: int = 1, dh: int = 1) -> Photo:
    grown = replace(photo)
    grown.inner_w_grid += dw
    grown.inner_h_grid += dh
    grown.outer_w_grid = grown.inner_w_grid + 2
    grown.outer_h_grid = grown.inner_h_grid + 2
    grown.inner_w_px = grown.inner_w_grid * 75
    grown.inner_h_px = grown.inner_h_grid * 75
    return grown


def photo_object_signature(photos: list[Photo]) -> tuple[int, ...]:
    return tuple(id(photo) for photo in photos)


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


def test_build_day_chunks_caps_at_five_photos():
    day0 = dt.datetime(2024, 1, 1, 12, 0, 0)
    photos = [
        make_test_photo(i, capture_dt=day0 + dt.timedelta(seconds=i)) for i in range(25)
    ]

    chunks = _build_day_chunks(photos)
    chunk_sizes = [len(chunk) for chunk in chunks]

    assert chunk_sizes == [5, 5, 5, 5, 5]
    assert all(len({p.day for p in chunk}) == 1 for chunk in chunks)


def test_plan_pages_for_photos_emits_progress_bars_when_debug_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    import photobook.lower_bound as lower_bound

    cfg = Config()
    cfg.debug_ascii = False
    photos = [make_test_photo(0), make_test_photo(1)]
    created: list[Any] = []

    class FakeTqdm:
        def __init__(self, *args: Any, **kwargs: Any):
            _ = args
            self.total = int(kwargs.get("total", 0))
            self.desc = kwargs.get("desc", "")
            self.leave = bool(kwargs.get("leave", True))
            self.n = 0
            self.closed = False
            self.postfix_updates: list[dict[str, Any]] = []
            created.append(self)

        def set_postfix(self, **kwargs: Any) -> None:
            self.postfix_updates.append(dict(kwargs))

        def refresh(self) -> None:
            return None

        def update(self, n: int = 1) -> None:
            self.n += n

        def close(self) -> None:
            self.closed = True

    def fake_solve_pages_lower_bound(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        max_pages: int | None = None,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_index_offset: int = 0,
    ) -> list[Any]:
        _ = (cfg_arg, max_pages, on_committed_page, page_index_offset)
        return [make_lb_page([photos_arg[0]])]

    def fake_solve_single_page_pool(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
        satisfy_photo_ids: set[int] | None = None,
    ) -> collage._SinglePagePoolSolveResult:
        _ = (
            cfg_arg,
            seed,
            require_all,
            force_selected_ids,
            required_photo_ids,
            satisfy_photo_ids,
        )
        return collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg),
            selected_photo_ids={photo.id for photo in photos_arg},
        )

    monkeypatch.setattr(collage, "_tqdm", FakeTqdm)
    monkeypatch.setattr(lower_bound, "solve_pages_lower_bound", fake_solve_pages_lower_bound)
    monkeypatch.setattr(
        collage, "_solve_single_page_pool_fit_only", fake_solve_single_page_pool
    )

    pages = plan_pages_for_photos(photos, cfg, seed=7)

    assert len(pages) == 1
    assert len(created) == 2
    overall = [bar for bar in created if bar.leave]
    per_page = [bar for bar in created if not bar.leave]
    assert len(overall) == 1
    assert len(per_page) == 1
    assert overall[0].total == len(photos)
    assert overall[0].n == len(photos)
    assert overall[0].closed is True
    assert per_page[0].closed is True
    assert any("attempt" in p for p in per_page[0].postfix_updates)


def test_plan_pages_for_photos_absorbs_singleton_leftover_with_shrunk_retry(
    monkeypatch: pytest.MonkeyPatch,
):
    import photobook.lower_bound as lower_bound

    cfg = Config()
    photos = [make_test_photo(i) for i in range(3)]
    solve_calls: list[list[Photo]] = []

    def fake_solve_pages_lower_bound(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        max_pages: int | None = None,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_index_offset: int = 0,
    ) -> list[Any]:
        _ = (cfg_arg, max_pages, on_committed_page, page_index_offset)
        return [make_lb_page(photos_arg[:2])]

    def fake_solve_single_page_pool(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
        satisfy_photo_ids: set[int] | None = None,
    ) -> collage._SinglePagePoolSolveResult | None:
        _ = (cfg_arg, seed, force_selected_ids, required_photo_ids, satisfy_photo_ids)
        solve_calls.append(photos_arg)
        if require_all:
            return collage._SinglePagePoolSolveResult(
                page=make_lb_page(photos_arg),
                selected_photo_ids={photo.id for photo in photos_arg},
            )
        return collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg[:2]),
            selected_photo_ids={photo.id for photo in photos_arg[:2]},
        )

    monkeypatch.setattr(lower_bound, "solve_pages_lower_bound", fake_solve_pages_lower_bound)
    monkeypatch.setattr(
        collage, "_solve_single_page_pool_fit_only", fake_solve_single_page_pool
    )

    pages = plan_pages_for_photos(photos, cfg, seed=7)

    assert len(pages) == 1
    assert [pl.photo_id for pl in pages[0].placements] == [0, 1, 2]
    assert len(solve_calls) == 2
    assert [photo.id for photo in solve_calls[1]] == [0, 1, 2]
    for original, retried in zip(photos, solve_calls[1], strict=True):
        assert retried.inner_w_px < original.inner_w_px
        assert retried.inner_h_px < original.inner_h_px


def test_plan_pages_for_photos_keeps_original_page_when_singleton_retry_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    import photobook.lower_bound as lower_bound

    cfg = Config()
    photos = [make_test_photo(i) for i in range(3)]
    committed_pages: list[list[int]] = []
    solve_calls: list[tuple[list[int], bool]] = []

    def fake_solve_pages_lower_bound(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        max_pages: int | None = None,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_index_offset: int = 0,
    ) -> list[Any]:
        _ = (cfg_arg, max_pages, on_committed_page, page_index_offset)
        return [make_lb_page(photos_arg[:2])]

    def fake_solve_single_page_pool(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
        satisfy_photo_ids: set[int] | None = None,
    ) -> collage._SinglePagePoolSolveResult | None:
        _ = (cfg_arg, seed, force_selected_ids, required_photo_ids, satisfy_photo_ids)
        solve_calls.append(([photo.id for photo in photos_arg], require_all))
        if require_all:
            return None
        return collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg[:2]),
            selected_photo_ids={photo.id for photo in photos_arg[:2]},
        )

    monkeypatch.setattr(lower_bound, "solve_pages_lower_bound", fake_solve_pages_lower_bound)
    monkeypatch.setattr(
        collage, "_solve_single_page_pool_fit_only", fake_solve_single_page_pool
    )

    pages = plan_pages_for_photos(
        photos,
        cfg,
        seed=7,
        on_committed_page=lambda page, _idx: committed_pages.append(
            [pl.photo_id for pl in page.placements]
        ),
    )

    assert len(pages) == 2
    assert [pl.photo_id for pl in pages[0].placements] == [0, 1]
    assert [pl.photo_id for pl in pages[1].placements] == [2]
    assert committed_pages == [[0, 1], [2]]
    assert solve_calls == [([0, 1, 2], False), ([0, 1, 2], True), ([2], False)]


def test_plan_pages_for_photos_skips_singleton_retry_when_more_than_one_would_remain(
    monkeypatch: pytest.MonkeyPatch,
):
    import photobook.lower_bound as lower_bound

    cfg = Config()
    photos = [make_test_photo(i) for i in range(4)]
    solve_calls: list[tuple[list[int], bool]] = []

    def fake_solve_pages_lower_bound(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        max_pages: int | None = None,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_index_offset: int = 0,
    ) -> list[Any]:
        _ = (cfg_arg, max_pages, on_committed_page, page_index_offset)
        return [make_lb_page(photos_arg[:2])]

    def fake_solve_single_page_pool(
        photos_arg: list[Photo],
        cfg_arg: Config,
        *,
        seed: int,
        require_all: bool = False,
        force_selected_ids: set[int] | None = None,
        required_photo_ids: set[int] | None = None,
        satisfy_photo_ids: set[int] | None = None,
    ) -> collage._SinglePagePoolSolveResult:
        _ = (cfg_arg, seed, force_selected_ids, required_photo_ids, satisfy_photo_ids)
        solve_calls.append(([photo.id for photo in photos_arg], require_all))
        return collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg[:2]),
            selected_photo_ids={photo.id for photo in photos_arg[:2]},
        )

    monkeypatch.setattr(lower_bound, "solve_pages_lower_bound", fake_solve_pages_lower_bound)
    monkeypatch.setattr(
        collage, "_solve_single_page_pool_fit_only", fake_solve_single_page_pool
    )

    pages = plan_pages_for_photos(photos, cfg, seed=7, max_pages=1)

    assert len(pages) == 1
    assert [pl.photo_id for pl in pages[0].placements] == [0, 1]
    assert solve_calls == [([0, 1, 2, 3], False)]


def test_solve_single_page_pool_fit_only_has_no_optimize_flag():
    import inspect

    params = inspect.signature(collage._solve_single_page_pool_fit_only).parameters
    assert "optimize" not in params


def test_solve_single_page_with_budget_uses_quality_solver(
    monkeypatch: pytest.MonkeyPatch,
):
    photo = make_test_photo(1)
    cfg = Config()
    called: dict[str, Any] = {}

    class FakePlacer:
        def __init__(
            self,
            photos_arg: list[Photo],
            cfg_arg: Config,
            max_pages: int | None = None,
            pinned_photo_ids: set[int] | None = None,
        ):
            called["photos"] = photos_arg
            called["cfg"] = cfg_arg
            called["max_pages"] = max_pages
            called["pinned_photo_ids"] = pinned_photo_ids

        def solve(self) -> list[PageLayout]:
            called["solve_called"] = True
            return [make_lb_page([photo])]

    monkeypatch.setattr(collage, "CPSatPlacer", FakePlacer)

    result = collage._solve_single_page_with_budget([photo], cfg)

    assert called["solve_called"] is True
    assert called["photos"] == [photo]
    assert called["cfg"] is cfg
    assert called["max_pages"] == 1
    assert result and len(result) == 1


def test_parse_args_time_flags():
    args = parse_args(["/tmp"])
    assert args.rough_time == 12.0

    args = parse_args(["/tmp", "--rough-time", "0.75"])
    assert args.rough_time == 0.75

    args = parse_args(["/tmp", "--final-time", "0.25"])
    assert args.final_time == 0.25


def test_parse_args_margin_default_is_one_sixteenth_inch():
    args = parse_args(["/tmp"])
    assert args.margin == pytest.approx(0.0625)


def test_parse_args_debug_and_debug_overlay_flags():
    args = parse_args(["/tmp"])
    assert args.debug is False
    assert args.debug_overlay is False

    args = parse_args(["/tmp", "--debug"])
    assert args.debug is True
    assert args.debug_overlay is False

    args = parse_args(["/tmp", "--debug-overlay"])
    assert args.debug_overlay is True
    assert args.debug is False

    args = parse_args(["/tmp", "--debug", "--debug-overlay"])
    assert args.debug is True
    assert args.debug_overlay is True


def test_parse_args_maxpage_flag():
    args = parse_args(["/tmp", "--maxpage", "3"])
    assert args.maxpage == 3


def test_parse_args_rough_final_zero_defaults_to_lower_bound_mode():
    args = parse_args(["/tmp", "--rough-time", "0", "--final-time", "0"])
    assert args.rough_time == 0.0
    assert args.final_time == 0.0


def test_main_without_heros_still_plans_pages(tmp_path: Path):
    from PIL import Image

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    out_dir = tmp_path / "out"
    img_path = input_dir / "one.jpg"
    Image.new("RGB", (200, 120), (255, 255, 255)).save(img_path)

    rc = collage.main(
        [
            str(input_dir),
            "--out",
            str(out_dir),
            "--faces",
            "none",
            "--rough-time",
            "0",
            "--final-time",
            "0",
            "--no-render",
        ]
    )
    assert rc == 0

    pages, complete, _ = load_final_pages_from_jsonl(out_dir / "final.jsonl", Config())
    assert complete is True
    assert len(pages) == 1
    assert len(pages[0].placements) == 1


def test_load_source_photos_saves_face_cache_before_flash_cache_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    cache_base = tmp_path / "cache"
    face_cache_name = collage.faces.face_cache_path(cache_base).name

    photo = make_test_photo(1)
    photo.path = str(input_dir / "one.jpg")
    photo.face_boxes_px = [(0.0, 0.0, 10.0, 10.0)]
    key = collage.faces._face_cache_key(photo.path, 1024, 0.2)
    score_record = {
        key: {
            "cache_key": key,
            "signature": collage.faces._score_signature(photo, 1024, 0.2),
            "detections": [{"id": 1, "classification": 2}],
            "missing_faces": [],
        }
    }
    events: list[tuple[str, str]] = []

    monkeypatch.setattr(collage, "discover_images", lambda _input_dir: [Path(photo.path)])
    monkeypatch.setattr(collage.faces, "default_cache_base", lambda _input_dir: cache_base)
    monkeypatch.setattr(
        collage.Photo,
        "read_photos",
        staticmethod(lambda *_args, **_kwargs: [photo]),
    )
    monkeypatch.setattr(collage.faces, "detect_faces", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        collage.faces,
        "ensure_flash_scores",
        lambda *_args, **_kwargs: events.append(("scores", "scores")) or score_record,
    )
    monkeypatch.setattr(
        collage.faces,
        "ensure_flash_curation",
        lambda metas, *_args, **_kwargs: len(metas),
    )
    monkeypatch.setattr(
        collage,
        "save_cache",
        lambda path, _data: events.append(("save", path.name)),
    )

    metas, heroes, regular = collage._load_source_photos_for_layout(
        input_dir,
        Config(),
        threads=1,
        faces_backend="insightface",
        gpus=None,
        det_size=1024,
        det_thresh=0.2,
        min_face_score=2,
        use_heros=False,
    )

    face_save_idx = events.index(("save", face_cache_name))
    score_idx = events.index(("scores", "scores"))

    assert face_save_idx < score_idx
    assert metas == [photo]
    assert heroes == []
    assert regular == [photo]


def test_main_rejects_margin_over_one_quarter(capsys: pytest.CaptureFixture[str]):
    rc = collage.main(["/tmp/does_not_matter", "--margin", "0.3", "--no-render"])
    assert rc == 1
    assert "--margin must be between 0.0 and 0.25 inches" in capsys.readouterr().err


def test_main_allows_non_grid_margin_value(capsys: pytest.CaptureFixture[str]):
    rc = collage.main(["/tmp/does_not_matter", "--margin", "0.1", "--no-render"])
    assert rc == 2
    assert "--margin must be between 0.0 and 0.25 inches" not in capsys.readouterr().err


def test_reflow_pages_with_page_time_emits_progress_bar_when_debug_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    cfg.debug_ascii = False
    photo = make_test_photo(1)
    page = make_lb_page([photo])
    photo_lookup = {photo.id: photo}
    created: list[Any] = []

    class FakeTqdm:
        def __init__(self, iterable, *args, **kwargs):
            self.iterable = iterable
            self.desc = kwargs.get("desc", "")
            self.total = int(kwargs.get("total", 0))
            self.closed = False
            self.n = 0
            self.postfix_str = ""
            created.append(self)

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix_str(self, value: str) -> None:
            self.postfix_str = value

        def close(self) -> None:
            self.closed = True

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        return [page]

    monkeypatch.setattr(collage, "_tqdm", FakeTqdm)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)

    result = reflow_pages_with_page_time(
        [page],
        photo_lookup,
        cfg,
        page_time=0.1,
        rough_time=0.1,
    )

    assert len(result) == 1
    assert len(created) == 1
    assert created[0].desc == "Final reflow"
    assert created[0].total == 1
    assert created[0].closed is True


def test_anchor_sparse_page_to_top_outer_edge_respects_page_parity(default_config: Config):
    cfg = default_config
    placements = [
        Placement(
            photo_id=1,
            path="/test/photo.jpg",
            face_count=0,
            outer=GridRect(20, 15, 10, 8),
            inner=GridRect(20, 15, 10, 8),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=80,
            occluded_area_est=0,
        ),
        Placement(
            photo_id=2,
            path="/test/photo2.jpg",
            face_count=0,
            outer=GridRect(35, 18, 12, 8),
            inner=GridRect(35, 18, 12, 8),
            face_rects_page=[],
            face_safe_rects_page=[],
            inner_area=96,
            occluded_area_est=0,
        ),
    ]
    page = PageLayout(placements)
    live = collage.PageState(cfg).live_rect()

    odd_page = collage._anchor_sparse_page_to_top_outer_edge(page, cfg, page_num=1)
    even_page = collage._anchor_sparse_page_to_top_outer_edge(page, cfg, page_num=2)

    assert min(pl.inner.x for pl in odd_page.placements) == live.x
    assert min(pl.inner.y for pl in odd_page.placements) == live.y
    assert max(pl.inner.x2 for pl in even_page.placements) == live.x2
    assert min(pl.inner.y for pl in even_page.placements) == live.y


def test_last_page_binpack_dpi_limited_skips_optimizer(monkeypatch: pytest.MonkeyPatch):
    cfg = Config()
    first_photo = make_test_photo(1)
    last_photo = make_test_photo(2)
    last_photo_b = make_test_photo(3)
    first_page = make_lb_page([first_photo])
    last_page = make_lb_page([last_photo, last_photo_b])
    photo_lookup = {photo.id: photo for photo in [first_photo, last_photo, last_photo_b]}
    bootstrap_layout = make_lb_page([last_photo, last_photo_b])
    solve_calls = {"count": 0}

    def fake_bootstrap(
        page_photos: list[Photo], _cfg: Config, page_num: int
    ) -> collage._LastPageBinpackBootstrapResult | None:
        if page_num != 2:
            return None
        assert [photo.id for photo in page_photos] == [last_photo.id, last_photo_b.id]
        return collage._LastPageBinpackBootstrapResult(
            layout=bootstrap_layout,
            photos=page_photos,
            dpi_limited=True,
            log_lines=["last_page_binpack seed=success"],
            layout_records=[],
        )

    def fake_run_reflow(*_args: Any, **_kwargs: Any) -> collage._ReflowPagePassResult:
        solve_calls["count"] += 1
        return collage._ReflowPagePassResult(
            layout=first_page,
            coverage=1.0,
            photos=[first_photo],
            pass_no=1,
            attempt=0,
            phase_label=None,
            entered_shrink_loop=False,
            final_solve_attempted=False,
            log_lines=[],
            layout_records=[],
        )

    monkeypatch.setattr(collage, "_bootstrap_last_page_binpack_growth", fake_bootstrap)
    monkeypatch.setattr(collage, "_run_reflow_page_pass", fake_run_reflow)

    result = reflow_pages_with_page_time(
        [first_page, last_page],
        photo_lookup,
        cfg,
        page_time=0.1,
        rough_time=0.1,
        page_numbers=[1, 2],
    )

    assert result == [first_page, bootstrap_layout]
    assert solve_calls["count"] == 1


def test_last_page_binpack_success_hands_off_to_grow_only_reflow(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    first_photo = make_test_photo(1)
    last_photo = make_test_photo(2)
    last_photo_b = make_test_photo(3)
    first_page = make_lb_page([first_photo])
    last_page = make_lb_page([last_photo, last_photo_b])
    seeded_layout = make_lb_page([last_photo, last_photo_b])
    grown_photo = grown_test_photo(last_photo)
    grown_photo_b = grown_test_photo(last_photo_b)
    final_layout = make_lb_page([grown_photo, grown_photo_b])
    photo_lookup = {photo.id: photo for photo in [first_photo, last_photo, last_photo_b]}
    reflow_calls: list[dict[str, Any]] = []

    def fake_bootstrap(
        page_photos: list[Photo], _cfg: Config, page_num: int
    ) -> collage._LastPageBinpackBootstrapResult | None:
        if page_num != 2:
            return None
        return collage._LastPageBinpackBootstrapResult(
            layout=seeded_layout,
            photos=[grown_photo, grown_photo_b],
            dpi_limited=False,
            log_lines=["last_page_binpack seed=success"],
            layout_records=[],
        )

    def fake_run_reflow(
        page: PageLayout,
        page_photos: list[Photo],
        _cfg: Config,
        *,
        grow_only: bool = False,
        page_num: int,
        rough_solve_time: float,
        final_solve_time: float,
        reflow_progress: Any = None,
        pass_no: int = 1,
    ) -> collage._ReflowPagePassResult:
        _ = (rough_solve_time, final_solve_time, reflow_progress)
        reflow_calls.append(
            {
                "page_num": page_num,
                "grow_only": grow_only,
                "page": page,
                "photo_ids": [photo.id for photo in page_photos],
                "pass_no": pass_no,
            }
        )
        if page_num == 1:
            return collage._ReflowPagePassResult(
                layout=first_page,
                coverage=1.0,
                photos=[first_photo],
                pass_no=pass_no,
                attempt=0,
                phase_label=None,
                entered_shrink_loop=False,
                final_solve_attempted=False,
                log_lines=[],
                layout_records=[],
            )
        return collage._ReflowPagePassResult(
            layout=final_layout,
            coverage=1.0,
            photos=page_photos,
            pass_no=pass_no,
            attempt=1,
            phase_label="grow",
            entered_shrink_loop=False,
            final_solve_attempted=False,
            log_lines=[],
            layout_records=[],
        )

    monkeypatch.setattr(collage, "_bootstrap_last_page_binpack_growth", fake_bootstrap)
    monkeypatch.setattr(collage, "_run_reflow_page_pass", fake_run_reflow)

    result = reflow_pages_with_page_time(
        [first_page, last_page],
        photo_lookup,
        cfg,
        page_time=0.1,
        rough_time=0.1,
        page_numbers=[1, 2],
    )

    assert result == [first_page, final_layout]
    assert reflow_calls[0]["page_num"] == 1
    assert reflow_calls[0]["grow_only"] is False
    assert reflow_calls[1]["page_num"] == 2
    assert reflow_calls[1]["grow_only"] is True
    assert reflow_calls[1]["page"] is seeded_layout
    assert reflow_calls[1]["photo_ids"] == [grown_photo.id, grown_photo_b.id]


def test_last_page_binpack_runs_for_sparse_last_page_with_three_photos(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    first_photo = make_test_photo(1)
    last_photo_a = make_test_photo(2)
    last_photo_b = make_test_photo(3)
    last_photo_c = make_test_photo(4)
    first_page = make_lb_page([first_photo])
    last_page = make_lb_page([last_photo_a, last_photo_b, last_photo_c])
    seeded_layout = make_lb_page([last_photo_a, last_photo_b, last_photo_c])
    photo_lookup = {
        photo.id: photo
        for photo in [first_photo, last_photo_a, last_photo_b, last_photo_c]
    }
    bootstrap_calls: list[tuple[int, list[int]]] = []
    reflow_calls: list[dict[str, Any]] = []

    def fake_bootstrap(
        page_photos: list[Photo], _cfg: Config, page_num: int
    ) -> collage._LastPageBinpackBootstrapResult | None:
        bootstrap_calls.append((page_num, [photo.id for photo in page_photos]))
        if page_num != 2:
            return None
        return collage._LastPageBinpackBootstrapResult(
            layout=seeded_layout,
            photos=page_photos,
            dpi_limited=False,
            log_lines=["last_page_binpack seed=success"],
            layout_records=[],
        )

    def fake_run_reflow(
        page: PageLayout,
        page_photos: list[Photo],
        _cfg: Config,
        *,
        grow_only: bool = False,
        page_num: int,
        rough_solve_time: float,
        final_solve_time: float,
        reflow_progress: Any = None,
        pass_no: int = 1,
    ) -> collage._ReflowPagePassResult:
        _ = (rough_solve_time, final_solve_time, reflow_progress)
        reflow_calls.append(
            {
                "page_num": page_num,
                "grow_only": grow_only,
                "page": page,
                "photo_ids": [photo.id for photo in page_photos],
                "pass_no": pass_no,
            }
        )
        if page_num == 1:
            return collage._ReflowPagePassResult(
                layout=first_page,
                coverage=1.0,
                photos=[first_photo],
                pass_no=pass_no,
                attempt=0,
                phase_label=None,
                entered_shrink_loop=False,
                final_solve_attempted=False,
                log_lines=[],
                layout_records=[],
            )
        return collage._ReflowPagePassResult(
            layout=seeded_layout,
            coverage=1.0,
            photos=page_photos,
            pass_no=pass_no,
            attempt=1,
            phase_label="grow",
            entered_shrink_loop=False,
            final_solve_attempted=False,
            log_lines=[],
            layout_records=[],
        )

    monkeypatch.setattr(collage, "_bootstrap_last_page_binpack_growth", fake_bootstrap)
    monkeypatch.setattr(collage, "_run_reflow_page_pass", fake_run_reflow)

    result = reflow_pages_with_page_time(
        [first_page, last_page],
        photo_lookup,
        cfg,
        page_time=0.1,
        rough_time=0.1,
        page_numbers=[1, 2],
    )

    assert result == [first_page, seeded_layout]
    assert bootstrap_calls == [
        (2, [last_photo_a.id, last_photo_b.id, last_photo_c.id])
    ]
    assert reflow_calls[1]["page_num"] == 2
    assert reflow_calls[1]["grow_only"] is True
    assert reflow_calls[1]["page"] is seeded_layout
    assert reflow_calls[1]["photo_ids"] == [
        last_photo_a.id,
        last_photo_b.id,
        last_photo_c.id,
    ]


def test_last_page_binpack_runs_for_last_page_without_photo_count_gate(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    first_photo = make_test_photo(1)
    last_photos = [make_test_photo(i) for i in range(2, 6)]
    first_page = make_lb_page([first_photo])
    last_page = make_lb_page(last_photos)
    seeded_layout = make_lb_page(last_photos)
    photo_lookup = {photo.id: photo for photo in [first_photo, *last_photos]}
    bootstrap_calls: list[tuple[int, list[int]]] = []
    reflow_calls: list[dict[str, Any]] = []

    def fake_bootstrap(
        page_photos: list[Photo], _cfg: Config, page_num: int
    ) -> collage._LastPageBinpackBootstrapResult | None:
        bootstrap_calls.append((page_num, [photo.id for photo in page_photos]))
        if page_num != 2:
            return None
        return collage._LastPageBinpackBootstrapResult(
            layout=seeded_layout,
            photos=page_photos,
            dpi_limited=False,
            log_lines=["last_page_binpack seed=success"],
            layout_records=[],
        )

    def fake_run_reflow(
        page: PageLayout,
        page_photos: list[Photo],
        _cfg: Config,
        *,
        grow_only: bool = False,
        page_num: int,
        rough_solve_time: float,
        final_solve_time: float,
        reflow_progress: Any = None,
        pass_no: int = 1,
    ) -> collage._ReflowPagePassResult:
        _ = (rough_solve_time, final_solve_time, reflow_progress)
        reflow_calls.append(
            {
                "page_num": page_num,
                "grow_only": grow_only,
                "page": page,
                "photo_ids": [photo.id for photo in page_photos],
                "pass_no": pass_no,
            }
        )
        if page_num == 1:
            return collage._ReflowPagePassResult(
                layout=first_page,
                coverage=1.0,
                photos=[first_photo],
                pass_no=pass_no,
                attempt=0,
                phase_label=None,
                entered_shrink_loop=False,
                final_solve_attempted=False,
                log_lines=[],
                layout_records=[],
            )
        return collage._ReflowPagePassResult(
            layout=seeded_layout,
            coverage=1.0,
            photos=page_photos,
            pass_no=pass_no,
            attempt=1,
            phase_label="grow",
            entered_shrink_loop=False,
            final_solve_attempted=False,
            log_lines=[],
            layout_records=[],
        )

    monkeypatch.setattr(collage, "_bootstrap_last_page_binpack_growth", fake_bootstrap)
    monkeypatch.setattr(collage, "_run_reflow_page_pass", fake_run_reflow)

    result = reflow_pages_with_page_time(
        [first_page, last_page],
        photo_lookup,
        cfg,
        page_time=0.1,
        rough_time=0.1,
        page_numbers=[1, 2],
    )

    assert result == [first_page, seeded_layout]
    assert bootstrap_calls == [(2, [photo.id for photo in last_photos])]
    assert reflow_calls[1]["page_num"] == 2
    assert reflow_calls[1]["grow_only"] is True
    assert reflow_calls[1]["page"] is seeded_layout
    assert reflow_calls[1]["photo_ids"] == [photo.id for photo in last_photos]


def test_reflow_pages_with_page_time_suppresses_progress_bar_when_debug_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    cfg.debug_ascii = True
    photo = make_test_photo(1)
    page = make_lb_page([photo])
    photo_lookup = {photo.id: photo}

    created: list[Any] = []

    class FakeTqdm:
        def __init__(self, *args, **kwargs):
            created.append(self)
            self.desc = kwargs.get("desc", "")

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        return [page]

    monkeypatch.setattr(collage, "_tqdm", FakeTqdm)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)

    reflow_pages_with_page_time(
        [page],
        photo_lookup,
        cfg,
        page_time=0.1,
        rough_time=0.1,
    )

    assert len(created) == 0


def test_reflow_pages_with_page_time_writes_detailed_page_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    photo = make_test_photo(1)
    page = make_lb_page([photo])
    page_b = make_lb_page([photo])
    page_c = make_lb_page([photo])
    page_d = make_lb_page([photo])
    photo_lookup = {photo.id: photo}
    solve_results = iter([[page_b], [page_c], [page_d]])

    monkeypatch.setattr(
        collage,
        "_solve_single_page_with_budget",
        lambda *_args, **_kwargs: next(solve_results),
    )
    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos, *_args, **_kwargs: (photos, True),
    )
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.05
        if candidate is page or candidate is page_b
        else 0.06
        if candidate is page_c
        else 1.0,
    )

    result = reflow_pages_with_page_time(
        [page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
        log_dir=tmp_path / "log",
    )

    assert result == [page_d]
    log_text = (tmp_path / "log" / "0001.log").read_text(encoding="utf-8")
    log_records = [
        json.loads(line)
        for line in (tmp_path / "log" / "0001.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert "incoming coverage=0.050" in log_text
    assert "scale_ratio=" in log_text
    assert "shrink=1" in log_text
    assert "target=[1]" in log_text
    assert "shrink=1 solved_coverage=0.060" in log_text
    assert "final_solve coverage=1.000" in log_text
    assert "output coverage=1.000" in log_text
    assert [record["stage"] for record in log_records] == [
        "reflow_iter_solve",
        "shrink_iter_solve",
        "final_solve",
    ]


def test_reflow_shrink_fallback_doubles_from_incoming_sizes_and_updates_tqdm(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    photos = [
        make_test_photo(0, outer_w_grid=24, outer_h_grid=16),
        make_test_photo(1, outer_w_grid=20, outer_h_grid=16),
        make_test_photo(2, outer_w_grid=16, outer_h_grid=12),
    ]
    incoming_page = make_lb_page(photos)
    grow_page = make_lb_page(photos)
    shrink_page = make_lb_page(photos)
    shrink_worse_page = make_lb_page(photos)
    final_page = make_lb_page(photos)
    photo_lookup = {photo.id: photo for photo in photos}
    shrink_calls: list[int] = []
    postfixes: list[str] = []
    solve_count = {"count": 0}
    real_shrink = collage._shrink_page_photo_on_long_side

    class FakeTqdm:
        def __init__(self, iterable, **kwargs):
            self.items = list(iterable)
            self.desc = kwargs.get("desc", "")

        def __iter__(self):
            return iter(self.items)

        def set_postfix_str(self, text: str) -> None:
            postfixes.append(text)

        def close(self) -> None:
            pass

    def wrapped_shrink(photo_arg: Photo, cfg_arg: Config) -> Photo:
        shrink_calls.append(photo_arg.id)
        return real_shrink(photo_arg, cfg_arg)

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_page]
        if solve_count["count"] == 2:
            return [shrink_page]
        if solve_count["count"] == 3:
            return [shrink_worse_page]
        return [final_page]

    monkeypatch.setattr(collage, "_tqdm", FakeTqdm)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos_arg, *_args, **_kwargs: (photos_arg, True),
    )
    monkeypatch.setattr(
        collage,
        "_max_scale_to_keep_300_dpi",
        lambda photo_arg, _cfg: 2.0 if photo_arg.id == 0 else 1.0,
    )
    monkeypatch.setattr(collage, "_shrink_page_photo_on_long_side", wrapped_shrink)
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.20
        if candidate is incoming_page or candidate is grow_page
        else 0.26
        if candidate is shrink_page
        else 0.24
        if candidate is shrink_worse_page
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
    )

    assert result_pages == [final_page]
    assert shrink_calls == [0, 0, 1]
    assert any(text.startswith("grow 1:") for text in postfixes)
    assert any(text.startswith("shrink 1:") for text in postfixes)
    assert any(text.startswith("shrink 2:") for text in postfixes)
    assert not any(text.startswith("shrink 3:") for text in postfixes)
    assert any(text.startswith("final:") for text in postfixes)


def test_reflow_grow_repeats_same_target_count_from_successful_sizes(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    photos = [make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(3)]
    incoming_page = make_lb_page(photos)
    grown_once = [grown_test_photo(photo) for photo in photos]
    grown_twice = [grown_test_photo(photo) for photo in grown_once]
    grow_page_1 = make_lb_page(grown_once)
    grow_page_2 = make_lb_page(grown_twice)
    photo_lookup = {photo.id: photo for photo in photos}
    embiggen_inputs: list[list[tuple[int, int, int]]] = []
    target_history: list[list[int]] = []
    solve_count = {"count": 0}
    photos_sig = [(photo.id, photo.inner_w_px, photo.inner_h_px) for photo in photos]
    grown_once_sig = [
        (photo.id, photo.inner_w_px, photo.inner_h_px) for photo in grown_once
    ]

    def fake_embiggen(
        photos_arg: list[Photo],
        _cfg: Config,
        _covered_ratio: float,
        **kwargs,
    ) -> tuple[list[Photo], bool]:
        sig = [(photo.id, photo.inner_w_px, photo.inner_h_px) for photo in photos_arg]
        embiggen_inputs.append(sig)
        target_history.append(sorted(kwargs["target_indices"]))
        if sig == photos_sig:
            return grown_once, True
        if sig == grown_once_sig:
            return grown_twice, True
        raise AssertionError("unexpected grow baseline")

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_page_1]
        return [grow_page_2]

    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(collage, "_max_scale_to_keep_300_dpi", lambda *_args, **_kwargs: 2.0)
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.20
        if candidate is incoming_page
        else 0.40
        if candidate is grow_page_1
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
    )

    assert result_pages == [grow_page_2]
    assert solve_count["count"] == 2
    assert embiggen_inputs == [photos_sig, grown_once_sig]
    assert target_history == [[0, 1, 2], [0, 1, 2]]


def test_reflow_grow_failure_retries_from_last_successful_sizes(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    photos = [make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(3)]
    incoming_page = make_lb_page(photos)
    grown_once = [grown_test_photo(photo) for photo in photos]
    grown_twice = [grown_test_photo(photo) for photo in grown_once]
    grown_half = [grown_test_photo(photo, dw=1, dh=0) if idx == 0 else photo for idx, photo in enumerate(grown_once)]
    grow_success_page = make_lb_page(grown_once)
    grow_fail_page = make_lb_page(grown_twice)
    grow_retry_page = make_lb_page(grown_half)
    photo_lookup = {photo.id: photo for photo in photos}
    embiggen_inputs: list[list[tuple[int, int, int]]] = []
    target_history: list[list[int]] = []
    solve_count = {"count": 0}
    photos_sig = [(photo.id, photo.inner_w_px, photo.inner_h_px) for photo in photos]
    grown_once_sig = [
        (photo.id, photo.inner_w_px, photo.inner_h_px) for photo in grown_once
    ]

    def fake_embiggen(
        photos_arg: list[Photo],
        _cfg: Config,
        _covered_ratio: float,
        **kwargs,
    ) -> tuple[list[Photo], bool]:
        sig = [(photo.id, photo.inner_w_px, photo.inner_h_px) for photo in photos_arg]
        embiggen_inputs.append(sig)
        target_history.append(sorted(kwargs["target_indices"]))
        targets = sorted(kwargs["target_indices"])
        if sig == photos_sig and targets == [0, 1, 2]:
            return grown_once, True
        if sig == grown_once_sig and targets == [0, 1, 2]:
            return grown_twice, True
        if sig == grown_once_sig and targets == [0]:
            return grown_half, True
        raise AssertionError("unexpected grow retry")

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_success_page]
        if solve_count["count"] == 2:
            return [grow_fail_page]
        return [grow_retry_page]

    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(collage, "_max_scale_to_keep_300_dpi", lambda *_args, **_kwargs: 2.0)
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.20
        if candidate is incoming_page
        else 0.40
        if candidate is grow_success_page
        else 0.40
        if candidate is grow_fail_page
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
    )

    assert result_pages == [grow_retry_page]
    assert solve_count["count"] == 3
    assert embiggen_inputs == [photos_sig, grown_once_sig, grown_once_sig]
    assert target_history == [[0, 1, 2], [0, 1, 2], [0]]


def test_reflow_grow_clips_to_scalable_count_without_repeating_same_attempt(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    photos = [make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(4)]
    incoming_page = make_lb_page(photos)
    grow_fail_page_1 = make_lb_page(photos)
    grow_fail_page_2 = make_lb_page(photos)
    shrink_page = make_lb_page(photos)
    final_page = make_lb_page(photos)
    photo_lookup = {photo.id: photo for photo in photos}
    target_history: list[list[int]] = []
    embiggen_inputs: list[list[tuple[int, int, int]]] = []
    solve_count = {"count": 0}
    photos_sig = [(photo.id, photo.inner_w_px, photo.inner_h_px) for photo in photos]

    def fake_embiggen(
        photos_arg: list[Photo],
        _cfg: Config,
        _covered_ratio: float,
        **kwargs,
    ) -> tuple[list[Photo], bool]:
        sig = [(photo.id, photo.inner_w_px, photo.inner_h_px) for photo in photos_arg]
        embiggen_inputs.append(sig)
        target_history.append(sorted(kwargs["target_indices"]))
        assert sig == photos_sig
        return photos_arg, True

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_fail_page_1]
        if solve_count["count"] == 2:
            return [grow_fail_page_2]
        if solve_count["count"] == 3:
            return [shrink_page]
        return [final_page]

    monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "_max_scale_to_keep_300_dpi",
        lambda photo_arg, _cfg: 2.0 if photo_arg.id in {0, 1} else 1.0,
    )
    monkeypatch.setattr(
        collage,
        "_shrink_largest_photos_once",
        lambda photos_arg, _cfg, _count: (photos_arg, [0], ["shrunk"], True),
    )
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.20
        if candidate is incoming_page
        else 0.20
        if candidate is grow_fail_page_1
        else 0.20
        if candidate is grow_fail_page_2
        else 0.30
        if candidate is shrink_page
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
    )

    assert result_pages == [final_page]
    assert solve_count["count"] == 4
    assert embiggen_inputs == [photos_sig, photos_sig]
    assert target_history == [[0, 1], [0]]


def test_reflow_shrink_stops_before_doubling_past_half_the_photos(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    photos = [make_test_photo(i, outer_w_grid=20, outer_h_grid=16) for i in range(6)]
    incoming_page = make_lb_page(photos)
    grow_page = make_lb_page(photos)
    shrink_page = make_lb_page(photos)
    shrink_better_page = make_lb_page(photos)
    final_page = make_lb_page(photos)
    photo_lookup = {photo.id: photo for photo in photos}
    postfixes: list[str] = []
    solve_count = {"count": 0}

    class FakeTqdm:
        def __init__(self, iterable, **kwargs):
            self.items = list(iterable)

        def __iter__(self):
            return iter(self.items)

        def set_postfix_str(self, text: str) -> None:
            postfixes.append(text)

        def close(self) -> None:
            pass

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_page]
        if solve_count["count"] == 2:
            return [shrink_page]
        if solve_count["count"] == 3:
            return [shrink_better_page]
        return [final_page]

    monkeypatch.setattr(collage, "_tqdm", FakeTqdm)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos_arg, *_args, **_kwargs: (photos_arg, True),
    )
    monkeypatch.setattr(
        collage,
        "_max_scale_to_keep_300_dpi",
        lambda photo_arg, _cfg: 2.0 if photo_arg.id == 0 else 1.0,
    )
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.50
        if candidate is incoming_page or candidate is grow_page
        else 0.56
        if candidate is shrink_page
        else 0.58
        if candidate is shrink_better_page
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
    )

    assert result_pages == [final_page]
    assert solve_count["count"] == 4
    assert any(text.startswith("shrink 1:") for text in postfixes)
    assert any(text.startswith("shrink 2:") for text in postfixes)
    assert not any(text.startswith("shrink 3:") for text in postfixes)


def test_reflow_shrink_stops_after_two_consecutive_worse_without_improvement(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = Config()
    photos = [
        make_test_photo(0, outer_w_grid=24, outer_h_grid=16),
        make_test_photo(1, outer_w_grid=20, outer_h_grid=16),
        make_test_photo(2, outer_w_grid=16, outer_h_grid=12),
    ]
    incoming_page = make_lb_page(photos)
    grow_page = make_lb_page(photos)
    shrink_worse_page = make_lb_page(photos)
    shrink_worse_page_2 = make_lb_page(photos)
    final_page = make_lb_page(photos)
    photo_lookup = {photo.id: photo for photo in photos}
    postfixes: list[str] = []
    solve_count = {"count": 0}

    class FakeTqdm:
        def __init__(self, iterable, **kwargs):
            self.items = list(iterable)

        def __iter__(self):
            return iter(self.items)

        def set_postfix_str(self, text: str) -> None:
            postfixes.append(text)

        def close(self) -> None:
            pass

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_page]
        if solve_count["count"] == 2:
            return [shrink_worse_page]
        if solve_count["count"] == 3:
            return [shrink_worse_page_2]
        return [final_page]

    monkeypatch.setattr(collage, "_tqdm", FakeTqdm)
    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos_arg, *_args, **_kwargs: (photos_arg, True),
    )
    monkeypatch.setattr(
        collage,
        "_max_scale_to_keep_300_dpi",
        lambda photo_arg, _cfg: 2.0 if photo_arg.id == 0 else 1.0,
    )
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.20
        if candidate is incoming_page or candidate is grow_page
        else 0.19
        if candidate is shrink_worse_page
        else 0.18
        if candidate is shrink_worse_page_2
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
    )

    assert result_pages == [final_page]
    assert any(text.startswith("shrink 1:") for text in postfixes)
    assert any(text.startswith("shrink 2:") for text in postfixes)
    assert not any(text.startswith("shrink 3:") for text in postfixes)


def test_reflow_shrink_stops_when_no_overlap_upper_bound_cannot_beat_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    photo = make_test_photo(1, outer_w_grid=20, outer_h_grid=16)
    incoming_page = make_lb_page([photo])
    grow_page = make_lb_page([photo])
    final_page = make_lb_page([photo])
    photo_lookup = {photo.id: photo}
    solve_count = {"count": 0}
    shrunk_photo = make_test_photo(50, outer_w_grid=20, outer_h_grid=16)
    shrunk_photo.inner_w_grid = 1
    shrunk_photo.inner_h_grid = 1

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        if solve_count["count"] == 1:
            return [grow_page]
        return [final_page]

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos_arg, *_args, **_kwargs: (photos_arg, True),
    )
    monkeypatch.setattr(collage, "_max_scale_to_keep_300_dpi", lambda *_args, **_kwargs: 2.0)
    monkeypatch.setattr(
        collage,
        "_shrink_largest_photos_once",
        lambda *_args, **_kwargs: ([shrunk_photo], [photo.id], ["tiny"], True),
    )
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.90
        if candidate is incoming_page or candidate is grow_page
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
        log_dir=tmp_path / "log",
    )

    assert result_pages == [final_page]
    assert solve_count["count"] == 2
    log_text = (tmp_path / "log" / "0001.log").read_text(encoding="utf-8")
    assert "stop=no_overlap_upper_bound" in log_text


def test_reflow_skips_final_when_rough_already_hits_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    cfg = Config()
    photo = make_test_photo(1, outer_w_grid=20, outer_h_grid=16)
    incoming_page = make_lb_page([photo])
    grow_page = make_lb_page([photo])
    photo_lookup = {photo.id: photo}
    solve_count = {"count": 0}

    def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
        solve_count["count"] += 1
        return [grow_page]

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos_arg, *_args, **_kwargs: (photos_arg, True),
    )
    monkeypatch.setattr(collage, "_max_scale_to_keep_300_dpi", lambda *_args, **_kwargs: 2.0)
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.95 if candidate is incoming_page else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        page_time=0.2,
        rough_time=0.2,
        log_dir=tmp_path / "log",
    )

    assert result_pages == [grow_page]
    assert solve_count["count"] == 1
    log_text = (tmp_path / "log" / "0001.log").read_text(encoding="utf-8")
    err = capsys.readouterr().err
    assert "final_solve skipped; rough_coverage_already_met_target=1.000" in log_text
    assert "final reflow final-solve-needed: 0" in err


def test_reflow_retries_once_with_relaxed_constraints_when_final_stays_under_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    cfg = Config()
    normal_overlap = 0.2
    cfg.overlap_max = normal_overlap
    photo = make_test_photo(1, outer_w_grid=24, outer_h_grid=16)
    incoming_page = make_lb_page([photo])
    shrink_first = make_lb_page([photo])
    final_first = make_lb_page([photo])
    shrink_second = make_lb_page([photo])
    final_second = make_lb_page([photo])
    photo_lookup = {photo.id: photo}
    solve_times: list[float] = []
    solve_cfgs: list[Config] = []
    embiggen_coverages: list[float] = []
    solve_results = iter([[shrink_first], [final_first], [shrink_second], [final_second]])

    monkeypatch.setattr(
        collage,
        "_embiggen_photos_to_reverse",
        lambda photos_arg, _cfg, covered_ratio, **_kwargs: (
            embiggen_coverages.append(covered_ratio) or photos_arg,
            False,
        ),
    )
    monkeypatch.setattr(collage, "_max_scale_to_keep_300_dpi", lambda *_args, **_kwargs: 2.0)

    def fake_solve(_photos: list[Photo], cfg_arg: Config) -> list[PageLayout]:
        solve_cfgs.append(cfg_arg)
        solve_times.append(cfg_arg.page_time)
        return next(solve_results)

    monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
    monkeypatch.setattr(
        collage,
        "calculate_page_coverage",
        lambda candidate, _cfg: 0.05
        if candidate is incoming_page
        else 0.06
        if candidate is shrink_first
        else 0.07
        if candidate is final_first
        else 0.08
        if candidate is shrink_second
        else 1.0,
    )

    result_pages = reflow_pages_with_page_time(
        [incoming_page],
        photo_lookup,
        cfg,
        rough_time=0.2,
        page_time=0.3,
        log_dir=tmp_path / "log",
    )

    assert result_pages == [final_second]
    assert solve_times == [0.2, 0.3, 0.2, 0.3]
    assert embiggen_coverages == [0.05, 0.05]
    assert [cfg_pass.overlap_max for cfg_pass in solve_cfgs[:2]] == [
        normal_overlap,
        normal_overlap,
    ]
    assert solve_cfgs[2].overlap_max == pytest.approx(normal_overlap * 1.5)
    assert solve_cfgs[3].overlap_max == pytest.approx(normal_overlap * 1.5)
    assert [cfg_pass.face_safe_in for cfg_pass in solve_cfgs] == [0.25, 0.25, 0.0, 0.0]
    log_text = (tmp_path / "log" / "0001.log").read_text(encoding="utf-8")
    log_records = [
        json.loads(line)
        for line in (tmp_path / "log" / "0001.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    err = capsys.readouterr().err
    assert (
        "retry_after_final_solve coverage=0.070 rough_time=0.200 final_time=0.300"
        f" face_safe_in=0.000 overlap_max={normal_overlap * 1.5:.3f}" in log_text
    )
    assert "retry_selected=pass2 coverage=1.000" in log_text
    assert [record["pass_no"] for record in log_records] == [1, 1, 2, 2]
    assert (
        "final reflow stats: shrink_loop_pages=1 double_plan_time_pages=1" in err
    )
    assert "final reflow source chart:" in err
    assert "Shrink 2x" in err
    assert "(1)" in err
    assert "final reflow shrink-best iterations: 1" in err
    assert "final reflow final-solve-needed: 1" in err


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


def test_format_page_number_spans():
    assert collage._format_page_number_spans([]) == "none"
    assert collage._format_page_number_spans([7]) == "7"
    assert collage._format_page_number_spans([1, 2, 3, 7, 8, 10]) == "1-3,7-8,10"


def test_parse_args_resume_mode():
    args = parse_args(["/tmp", "--resume", "rough"])
    assert args.resume == "rough"


def test_parse_args_resume_out():
    args = parse_args(["/tmp", "--resume", "final", "--resume-out", "saved"])
    assert args.resume == "final"
    assert args.resume_out == "saved"


def test_main_with_resume_final_runs_final_reflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    photo = make_test_photo(0, outer_w_grid=20, outer_h_grid=16, face_count=0)
    cfg = Config()
    called: dict[str, Any] = {}
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    plan_path = resume_dir / "plan.jsonl"
    write_plan_jsonl(plan_path, cfg, [make_lb_page([photo])])

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (log_dir, page_index_offset, page_numbers)
        called["reflow_called"] = True
        called["photo_lookup_size"] = len(photo_lookup)
        called["page_time"] = page_time
        called["rough_time"] = rough_time
        called["cfg_dpi"] = cfg.dpi
        return pages_arg

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([photo], [], [photo]),
    )
    monkeypatch.setattr(
        collage,
        "_solve_single_page_pool_fit_only",
        lambda photos_arg, *_args, **_kwargs: collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg),
            selected_photo_ids={p.id for p in photos_arg},
        ),
    )
    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)

    out_dir = tmp_path / "out"
    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "final",
            "--resume-out",
            str(resume_dir),
            "--no-render",
        ]
    )

    assert rc == 0
    assert called["reflow_called"] is True
    assert called["photo_lookup_size"] == 1
    assert called["page_time"] == 1.0
    assert called["rough_time"] == 12.0


def test_main_with_resume_final_skips_final_reflow_when_final_time_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    photo = make_test_photo(0, outer_w_grid=20, outer_h_grid=16, face_count=0)
    resume_pages = [make_lb_page([photo])]
    called: dict[str, bool] = {}
    cfg = Config()
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    final_path = resume_dir / "final.jsonl"
    write_final_jsonl(final_path, cfg, resume_pages)

    def fake_reflow(*_args: Any, **_kwargs: Any) -> list[PageLayout]:
        called["reflow_called"] = True
        return []

    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)

    out_dir = tmp_path / "out"
    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "final",
            "--resume-out",
            str(resume_dir),
            "--final-time",
            "0",
            "--no-render",
        ]
    )

    assert rc == 0
    assert called.get("reflow_called", False) is False


def test_main_writes_jpg_once_after_lower_bound_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from PIL import Image

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    out_dir = tmp_path / "out"
    img_path = input_dir / "one.jpg"
    Image.new("RGB", (200, 120), (255, 255, 255)).save(img_path)

    render_calls: dict[str, Any] = {"count": 0}

    def fake_render_jpg_pages(
        pages_arg: list[PageLayout], cfg: Config, out_dir_arg: Path, start_index: int = 0
    ) -> None:
        render_calls["count"] += 1
        render_calls["pages"] = pages_arg
        render_calls["out_dir"] = out_dir_arg
        render_calls["start_index"] = start_index

    monkeypatch.setattr(collage, "render_gpu_jpg_pages", fake_render_jpg_pages)

    rc = collage.main(
        [
            str(input_dir),
            "--out",
            str(out_dir),
            "--faces",
            "none",
            "--rough-time",
            "0",
            "--final-time",
            "0",
            "--format",
            "jpg",
        ]
    )

    assert rc == 0
    assert render_calls["count"] == 1
    assert len(render_calls["pages"]) == 1
    assert render_calls["out_dir"] == out_dir / "quick_jpg"
    assert render_calls["start_index"] == 0


def test_main_writes_jpg_after_final_reflow_for_regular_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from PIL import Image

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    out_dir = tmp_path / "out"
    Image.new("RGB", (200, 120), (255, 255, 255)).save(input_dir / "one.jpg")

    rough_photo = make_test_photo(10, outer_w_grid=20, outer_h_grid=16)
    final_photo = make_test_photo(20, outer_w_grid=20, outer_h_grid=16)
    rough_pages = [make_lb_page([rough_photo])]
    final_pages = [make_lb_page([final_photo])]
    called: dict[str, Any] = {"plan_called": False, "reflow_called": False}
    render_calls: dict[str, Any] = {"count": 0}

    def fake_plan_regular_pages(
        photos: list[Photo],
        cfg: Config,
        seed: int,
        max_pages: int | None,
        rough_time: float,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        on_rough_attempt: Callable[[dict[str, Any]], None] | None = None,
        page_index_offset: int = 0,
    ) -> list[PageLayout]:
        _ = (photos, cfg, seed, max_pages, on_rough_attempt, page_index_offset)
        called["plan_called"] = True
        called["plan_rough_time"] = rough_time
        if on_committed_page is not None:
            for idx, page in enumerate(rough_pages):
                on_committed_page(page, idx)
        return rough_pages

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (
            photo_lookup,
            cfg,
            on_committed_page,
            page_time,
            rough_time,
            log_dir,
            page_index_offset,
            page_numbers,
        )
        called["reflow_called"] = True
        called["reflow_input_pages"] = pages_arg
        called["reflow_page_time"] = page_time
        called["reflow_rough_time"] = rough_time
        return final_pages

    def fake_render_jpg_pages(
        pages_arg: list[PageLayout], cfg: Config, out_dir_arg: Path, start_index: int = 0
    ) -> None:
        render_calls["count"] += 1
        render_calls["pages"] = pages_arg
        render_calls["out_dir"] = out_dir_arg

    monkeypatch.setattr(collage, "_plan_regular_pages", fake_plan_regular_pages)
    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)
    monkeypatch.setattr(collage, "render_gpu_jpg_pages", fake_render_jpg_pages)

    rc = collage.main(
        [
            str(input_dir),
            "--out",
            str(out_dir),
            "--faces",
            "none",
            "--rough-time",
            "0.5",
            "--final-time",
            "0.25",
            "--format",
            "jpg",
        ]
    )

    assert rc == 0
    assert called["plan_called"] is True
    assert called["reflow_called"] is True
    assert called["reflow_input_pages"] == rough_pages
    assert called["reflow_page_time"] == 0.25
    assert called["reflow_rough_time"] == 0.5
    assert render_calls["count"] == 1
    assert render_calls["pages"] == final_pages
    assert render_calls["out_dir"] == out_dir / "quick_jpg"


def test_main_with_resume_final_writes_jpg_after_final_reflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    photo = make_test_photo(0, outer_w_grid=20, outer_h_grid=16, face_count=0)
    resume_pages = [make_lb_page([photo])]
    final_pages = [make_lb_page([make_test_photo(1, outer_w_grid=20, outer_h_grid=16)])]
    called: dict[str, Any] = {"reflow_called": False}
    render_calls: dict[str, Any] = {"count": 0}
    cfg = Config()
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    plan_path = resume_dir / "plan.jsonl"
    write_plan_jsonl(plan_path, cfg, [make_lb_page([photo])])

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (
            photo_lookup,
            cfg,
            on_committed_page,
            page_time,
            rough_time,
            log_dir,
            page_index_offset,
            page_numbers,
        )
        called["reflow_called"] = True
        called["reflow_input_pages"] = pages_arg
        return final_pages

    def fake_render_jpg_pages(
        pages_arg: list[PageLayout], cfg: Config, out_dir_arg: Path, start_index: int = 0
    ) -> None:
        render_calls["count"] += 1
        render_calls["pages"] = pages_arg
        render_calls["out_dir"] = out_dir_arg

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([photo], [], [photo]),
    )
    monkeypatch.setattr(
        collage,
        "_solve_single_page_pool_fit_only",
        lambda photos_arg, *_args, **_kwargs: collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg),
            selected_photo_ids={p.id for p in photos_arg},
        ),
    )
    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)
    monkeypatch.setattr(collage, "render_gpu_jpg_pages", fake_render_jpg_pages)

    out_dir = tmp_path / "out"
    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "final",
            "--resume-out",
            str(resume_dir),
            "--format",
            "jpg",
        ]
    )

    assert rc == 0
    assert called["reflow_called"] is True
    assert called["reflow_input_pages"] == resume_pages
    assert render_calls["count"] == 1
    assert render_calls["pages"] == final_pages
    assert render_calls["out_dir"] == out_dir / "quick_jpg"


def test_resume_artifact_dir_resolution_uses_out_dir_when_no_value():
    out_dir = Path("/tmp/book")
    assert _resume_artifact_dir_from_args(None, out_dir) == out_dir
    assert _resume_artifact_dir_from_args("/tmp/resume", out_dir) == Path(
        "/tmp/resume"
    )


def test_main_with_resume_rough_restarts_final_even_when_final_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    p0 = make_test_photo(0)
    p1 = make_test_photo(1)
    plan_pages = [make_lb_page([p0]), make_lb_page([p1])]
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    out_dir = tmp_path / "out"
    plan_path = resume_dir / "plan.jsonl"
    final_path = resume_dir / "final.jsonl"
    write_plan_jsonl(plan_path, cfg, plan_pages)
    write_final_jsonl(final_path, cfg, [make_lb_page([p0])], complete=False)

    called: dict[str, Any] = {}

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([p0, p1], [], [p0, p1]),
    )
    monkeypatch.setattr(
        collage,
        "_solve_single_page_pool_fit_only",
        lambda photos_arg, *_args, **_kwargs: collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg),
            selected_photo_ids={p.id for p in photos_arg},
        ),
    )

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (
            photo_lookup,
            cfg,
            page_time,
            rough_time,
            log_dir,
            page_index_offset,
            page_numbers,
        )
        called["pages_arg"] = pages_arg
        if on_committed_page is not None:
            for idx, page in enumerate(pages_arg):
                committed_idx = (
                    page_numbers[idx] - 1 if page_numbers is not None else idx
                )
                on_committed_page(page, committed_idx)
        return pages_arg

    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)

    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "rough",
            "--resume-out",
            str(resume_dir),
            "--no-render",
        ]
    )

    assert rc == 0
    assert len(called["pages_arg"]) == 2
    assert called["pages_arg"] == plan_pages
    pages, complete, _ = load_final_pages_from_jsonl(out_dir / "final.jsonl", Config())
    assert complete is True
    assert len(pages) == 2


def test_main_with_resume_rough_replays_only_final_pages_without_prior_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    p0 = make_test_photo(0)
    p1 = make_test_photo(1)
    initial_plan_page = make_lb_page([p0])
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    out_dir = tmp_path / "out"
    write_plan_jsonl(resume_dir / "plan.jsonl", cfg, [initial_plan_page], complete=False)
    cached_page_1 = make_lb_page([p0])
    cached_page_2 = make_lb_page([p1])
    write_final_jsonl(
        resume_dir / "final.jsonl",
        cfg,
        [cached_page_1, cached_page_2],
        complete=False,
    )

    called: dict[str, Any] = {}
    replanned_page_2 = make_lb_page([p1])
    reflowed_page_1 = make_lb_page([p0])

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([p0, p1], [], [p0, p1]),
    )

    def fake_plan_regular_pages(
        photos: list[Photo],
        cfg: Config,
        seed: int,
        max_pages: int | None,
        rough_time: float,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        on_rough_attempt: Callable[[dict[str, Any]], None] | None = None,
        page_index_offset: int = 0,
    ) -> list[PageLayout]:
        _ = (cfg, seed, max_pages, rough_time, on_rough_attempt)
        called["planned_photo_ids"] = [photo.id for photo in photos]
        called["page_index_offset"] = page_index_offset
        if on_committed_page is not None:
            on_committed_page(replanned_page_2, page_index_offset)
        return [replanned_page_2]

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (photo_lookup, cfg, page_time, rough_time, log_dir, page_index_offset)
        called["reflow_pages_arg"] = pages_arg
        called["reflow_page_numbers"] = page_numbers
        if on_committed_page is not None:
            on_committed_page(reflowed_page_1, 0)
        return [reflowed_page_1]

    monkeypatch.setattr(collage, "_plan_regular_pages", fake_plan_regular_pages)
    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)

    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "rough",
            "--resume-out",
            str(resume_dir),
            "--no-render",
        ]
    )

    assert rc == 0
    assert called["planned_photo_ids"] == [p1.id]
    assert called["page_index_offset"] == 1
    assert called["reflow_pages_arg"] == [initial_plan_page]
    assert called["reflow_page_numbers"] == [1]
    pages, complete, _ = load_final_pages_from_jsonl(out_dir / "final.jsonl", Config())
    assert complete is True
    assert pages == [reflowed_page_1, cached_page_2]


def test_main_with_partial_final_resume_only_reflows_remaining_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    p0 = make_test_photo(0)
    p1 = make_test_photo(1)
    p2 = make_test_photo(2)
    p3 = make_test_photo(3)

    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    out_dir = tmp_path / "out"
    plan_path = resume_dir / "plan.jsonl"
    final_path = resume_dir / "final.jsonl"
    write_plan_jsonl(plan_path, cfg, [make_lb_page([p0, p1]), make_lb_page([p2, p3])])
    write_final_jsonl(final_path, cfg, [make_lb_page([p0, p1])], complete=False)

    called: dict[str, Any] = {}
    reflow_result = [make_lb_page([p2, p3])]

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([p0, p1, p2, p3], [], [p0, p1, p2, p3]),
    )
    monkeypatch.setattr(
        collage,
        "_solve_single_page_pool_fit_only",
        lambda photos_arg, *_args, **_kwargs: collage._SinglePagePoolSolveResult(
            page=make_lb_page(photos_arg),
            selected_photo_ids={p.id for p in photos_arg},
        ),
    )

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (cfg, on_committed_page, log_dir, page_index_offset, page_numbers)
        called["pages_arg"] = pages_arg
        called["photo_lookup_size"] = len(photo_lookup)
        called["page_time"] = page_time
        called["rough_time"] = rough_time
        if on_committed_page is not None:
            committed_idx = page_numbers[0] - 1 if page_numbers is not None else 0
            on_committed_page(reflow_result[0], committed_idx)
        return reflow_result

    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)

    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "final",
            "--resume-out",
            str(resume_dir),
            "--no-render",
        ]
    )

    assert rc == 0
    assert len(called["pages_arg"]) == 1
    assert [pl.photo_id for pl in called["pages_arg"][0].placements] == [p2.id, p3.id]
    pages, complete, _ = load_final_pages_from_jsonl(out_dir / "final.jsonl", Config())
    assert complete is True
    assert len(pages) == 2


def test_main_with_sparse_final_resume_reflows_missing_pages_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config()
    p0 = make_test_photo(0)
    p1 = make_test_photo(1)
    p2 = make_test_photo(2)
    plan_pages = [make_lb_page([p0]), make_lb_page([p1]), make_lb_page([p2])]
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    out_dir = tmp_path / "out"
    write_plan_jsonl(resume_dir / "plan.jsonl", cfg, plan_pages)
    collage._write_final_page_records_artifact(
        resume_dir / "final.jsonl",
        [(1, plan_pages[0]), (3, plan_pages[2])],
        cfg=cfg,
        stage_page_time=1.0,
        complete=False,
    )

    called: dict[str, Any] = {}
    reflow_result = [make_lb_page([p1])]

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([p0, p1, p2], [], [p0, p1, p2]),
    )

    def fake_reflow(
        pages_arg: list[PageLayout],
        photo_lookup: dict[int, Photo],
        cfg: Config,
        on_committed_page: Callable[[PageLayout, int], None] | None = None,
        page_time: float | None = None,
        rough_time: float | None = None,
        log_dir: Path | None = None,
        page_index_offset: int = 0,
        page_numbers: list[int] | None = None,
    ) -> list[PageLayout]:
        _ = (photo_lookup, cfg, page_time, rough_time, log_dir, page_index_offset)
        called["pages_arg_ids"] = [
            [pl.photo_id for pl in page.placements] for page in pages_arg
        ]
        called["page_numbers"] = page_numbers
        if on_committed_page is not None:
            for idx, page in enumerate(reflow_result):
                committed_idx = (
                    page_numbers[idx] - 1 if page_numbers is not None else idx
                )
                on_committed_page(page, committed_idx)
        return reflow_result

    monkeypatch.setattr(collage, "reflow_pages_with_page_time", fake_reflow)

    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "final",
            "--resume-out",
            str(resume_dir),
            "--no-render",
        ]
    )

    assert rc == 0
    assert called["pages_arg_ids"] == [[p1.id]]
    assert called["page_numbers"] == [2]
    pages, complete, _ = load_final_pages_from_jsonl(out_dir / "final.jsonl", Config())
    assert complete is True
    assert [[pl.photo_id for pl in page.placements] for page in pages] == [
        [p0.id],
        [p1.id],
        [p2.id],
    ]


def test_main_with_sparse_final_resume_logs_cached_vs_missing_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    cfg = Config()
    p0 = make_test_photo(0)
    p1 = make_test_photo(1)
    p2 = make_test_photo(2)
    plan_pages = [make_lb_page([p0]), make_lb_page([p1]), make_lb_page([p2])]
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    out_dir = tmp_path / "out"
    write_plan_jsonl(resume_dir / "plan.jsonl", cfg, plan_pages)
    collage._write_final_page_records_artifact(
        resume_dir / "final.jsonl",
        [(1, plan_pages[0]), (3, plan_pages[2])],
        cfg=cfg,
        stage_page_time=1.0,
        complete=False,
    )

    monkeypatch.setattr(
        collage,
        "_load_source_photos_for_layout",
        lambda *_args, **_kwargs: ([p0, p1, p2], [], [p0, p1, p2]),
    )
    monkeypatch.setattr(
        collage,
        "reflow_pages_with_page_time",
        lambda pages_arg, *_args, **_kwargs: pages_arg,
    )

    rc = collage.main(
        [
            str(tmp_path / "images"),
            "--out",
            str(out_dir),
            "--resume",
            "final",
            "--resume-out",
            str(resume_dir),
            "--no-render",
        ]
    )

    assert rc == 0
    err = capsys.readouterr().err
    assert "Resume final: recomputing 1 pages;" in err
    assert "cached=[1,3]" in err
    assert "missing=[2]" in err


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


def test_print_rough_time_histogram_uses_success_samples_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    collage._print_rough_time_histogram([0.2, 0.4, 0.6])

    err = capsys.readouterr().err
    assert "rough timing summary: samples=3" in err
    assert "rough timing histogram (seconds):" in err


def test_print_rough_success_count_histogram(
    capsys: pytest.CaptureFixture[str],
) -> None:
    collage._print_rough_success_count_histogram([1, 2, 2, 4])

    err = capsys.readouterr().err
    assert "rough success-count summary: samples=4" in err
    assert "rough success-count histogram (successes/page):" in err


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
        assert coverage == pytest.approx(inner_expected)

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
        expected = covered_by_inner / live_area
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
        for photo in photos:
            photo.face_boxes_px = []
            photo.populate_sizes(cfg)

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
            target_indices: set[int] | None = None,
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
                [original_page], photo_lookup, cfg
            )
        finally:
            monkeypatch.undo()

        assert solve_calls["count"] >= 2
        assert embiggen_calls["count"] >= 1
        assert len(result_pages) == 1

    def test_reflow_skips_iterative_loop_when_incoming_layout_hits_target_coverage(
        self, default_config: Config
    ):
        cfg = default_config
        photo = make_test_photo(1, outer_w_grid=20, outer_h_grid=16)
        page = make_lb_page([photo])
        photo_lookup = {photo.id: photo}

        solve_calls = {"count": 0}
        embiggen_calls = {"count": 0}

        def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
            solve_calls["count"] += 1
            return [page]

        def fake_embiggen(
            _photos: list[Photo],
            _cfg: Config,
            _covered_ratio: float,
            debug: bool = False,
            page_no: int = 0,
            reverse_scale: float | None = None,
            target_indices: set[int] | None = None,
        ) -> tuple[list[Photo], bool]:
            embiggen_calls["count"] += 1
            return _photos, False

        threshold = collage.REFLOW_TARGET_COVERAGE
        coverage_values = iter(
            [
                threshold + 0.0005,
                threshold + 0.0006,
                threshold + 0.0006,
                threshold + 0.0006,
            ]
        )

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
        monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)
        monkeypatch.setattr(
            collage,
            "calculate_page_coverage",
            lambda _page, _cfg: next(coverage_values),
        )

        try:
            result_pages = reflow_pages_with_page_time(
                [page], photo_lookup, cfg
            )
        finally:
            monkeypatch.undo()

        assert solve_calls["count"] == 0
        assert embiggen_calls["count"] == 0
        assert len(result_pages) == 1

    def test_reflow_retries_with_smaller_target_subset_after_rough_solve_failure(
        self, default_config: Config
    ):
        cfg = default_config
        photos = [
            make_test_photo(i, outer_w_grid=20, outer_h_grid=16)
            for i in range(4)
        ]
        incoming_page = make_lb_page(photos)
        improved_page = make_lb_page(photos)
        final_page = make_lb_page(photos)
        photo_lookup = {photo.id: photo for photo in photos}

        solve_calls = {"count": 0}
        embiggen_targets: list[set[int] | None] = []

        def fake_solve(_photos: list[Photo], _cfg: Config) -> list[PageLayout]:
            solve_calls["count"] += 1
            if solve_calls["count"] == 1:
                return []
            if solve_calls["count"] == 2:
                return [improved_page]
            return [final_page]

        def fake_embiggen(
            photos_input: list[Photo],
            cfg_arg: Config,
            _covered_ratio: float,
            debug: bool = False,
            page_no: int = 0,
            reverse_scale: float | None = None,
            target_indices: set[int] | None = None,
        ) -> tuple[list[Photo], bool]:
            _ = (debug, page_no, reverse_scale)
            embiggen_targets.append(
                None if target_indices is None else set(target_indices)
            )
            target_ids = (
                {photo.id for photo in photos_input}
                if target_indices is None
                else set(target_indices)
            )
            return (
                [
                    (
                        collage._scaled_page_photo(photo, cfg_arg, 1.1)
                        if photo.id in target_ids
                        else photo
                    )
                    for photo in photos_input
                ],
                True,
            )

        def fake_coverage(page: PageLayout, _cfg: Config) -> float:
            if page is incoming_page:
                return 0.50
            if page is improved_page:
                return 1.0
            return 1.0

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(collage, "_solve_single_page_with_budget", fake_solve)
        monkeypatch.setattr(collage, "_embiggen_photos_to_reverse", fake_embiggen)
        monkeypatch.setattr(collage, "calculate_page_coverage", fake_coverage)
        monkeypatch.setattr(
            collage,
            "_max_scale_to_keep_300_dpi",
            lambda _photo, _cfg: 2.0,
        )

        try:
            result_pages = reflow_pages_with_page_time(
                [incoming_page], photo_lookup, cfg
            )
        finally:
            monkeypatch.undo()

        assert solve_calls["count"] == 2
        assert embiggen_targets == [{0, 1, 2, 3}, {0, 1}]
        assert len(result_pages) == 1
        assert result_pages[0] is improved_page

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

    def test_scaled_page_photo_forces_minimum_grid_growth_after_noop_snap(
        self, default_config: Config, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = default_config
        photo = make_test_photo(
            photo_id=1,
            outer_w_grid=20,
            outer_h_grid=16,
        )

        monkeypatch.setattr(collage, "_quantize_scale_to_grid_units", lambda *_args: 1.0)

        scaled = _scaled_page_photo(photo, cfg, 1.2)

        assert scaled.inner_w_grid > photo.inner_w_grid or scaled.inner_h_grid > photo.inner_h_grid
