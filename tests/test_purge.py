from pathlib import Path

import purge

from photobook.collage import (
    Config,
    PageLayout,
    Placement,
    _load_jsonl_artifact,
    _write_final_jsonl_artifact,
    calculate_page_coverage,
)
from photobook.rect import GridRect


def _page_with_inner_rect(page_no: int, rect: GridRect) -> PageLayout:
    return PageLayout(
        [
            Placement(
                photo_id=page_no,
                path=f"/test/photo_{page_no}.jpg",
                face_count=0,
                outer=rect,
                inner=rect,
                face_rects_page=[],
                face_safe_rects_page=[],
                inner_area=rect.w * rect.h,
                occluded_area_est=0,
            )
        ]
    )


def test_filter_qualifying_final_pages_drops_only_undercovered_pages():
    cfg = Config()
    good_page = _page_with_inner_rect(1, GridRect(2, 2, 52, 40))
    bad_page = _page_with_inner_rect(2, GridRect(2, 2, 40, 30))
    also_good_page = _page_with_inner_rect(3, GridRect(2, 2, 52, 40))

    kept_pages, dropped_pages = purge.filter_qualifying_final_pages(
        [(1, good_page), (2, bad_page), (3, also_good_page)], cfg
    )

    assert calculate_page_coverage(good_page, cfg) >= purge.REFLOW_TARGET_COVERAGE
    assert calculate_page_coverage(bad_page, cfg) < purge.REFLOW_TARGET_COVERAGE
    assert kept_pages == [(1, good_page), (3, also_good_page)]
    assert dropped_pages == [
        (2, calculate_page_coverage(bad_page, cfg)),
    ]


def test_purge_undercovered_final_pages_rewrites_sparse_incomplete_file(tmp_path: Path):
    cfg = Config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_path = out_dir / "final.jsonl"
    pages = [
        _page_with_inner_rect(1, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(2, GridRect(2, 2, 40, 30)),
        _page_with_inner_rect(3, GridRect(2, 2, 52, 40)),
    ]
    _write_final_jsonl_artifact(
        final_path,
        pages,
        cfg=cfg,
        stage_page_time=1.5,
        complete=True,
    )

    dropped_pages, kept_count = purge.purge_undercovered_final_pages(out_dir)

    assert dropped_pages == [(2, calculate_page_coverage(pages[1], cfg))]
    assert kept_count == 2
    rewritten_records, complete, header = purge.load_final_page_records_from_jsonl(
        final_path, Config()
    )
    assert rewritten_records == [(1, pages[0]), (3, pages[2])]
    assert complete is False
    assert header["stage_page_time"] == 1.5
    state = _load_jsonl_artifact(final_path, Config())
    assert state.complete_record is None


def test_purge_undercovered_final_pages_leaves_qualifying_file_unchanged(tmp_path: Path):
    cfg = Config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_path = out_dir / "final.jsonl"
    pages = [
        _page_with_inner_rect(1, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(2, GridRect(2, 2, 52, 40)),
    ]
    _write_final_jsonl_artifact(
        final_path,
        pages,
        cfg=cfg,
        stage_page_time=2.0,
        complete=True,
    )
    original_text = final_path.read_text(encoding="utf-8")

    dropped_pages, kept_count = purge.purge_undercovered_final_pages(out_dir)

    assert kept_count == 2
    assert dropped_pages == []
    assert final_path.read_text(encoding="utf-8") == original_text


def test_purge_undercovered_final_pages_deletes_specific_page(tmp_path: Path):
    cfg = Config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_path = out_dir / "final.jsonl"
    pages = [
        _page_with_inner_rect(1, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(2, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(3, GridRect(2, 2, 52, 40)),
    ]
    _write_final_jsonl_artifact(
        final_path,
        pages,
        cfg=cfg,
        stage_page_time=2.0,
        complete=True,
    )

    dropped_pages, kept_count = purge.purge_undercovered_final_pages(out_dir, page_no=2)

    assert dropped_pages == [(2, calculate_page_coverage(pages[1], cfg))]
    assert kept_count == 2
    rewritten_records, complete, _ = purge.load_final_page_records_from_jsonl(
        final_path, Config()
    )
    assert rewritten_records == [(1, pages[0]), (3, pages[2])]
    assert complete is False


def test_purge_main_dry_run_is_default_and_supports_page_flag(
    tmp_path: Path, capsys
):
    cfg = Config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_path = out_dir / "final.jsonl"
    pages = [
        _page_with_inner_rect(1, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(2, GridRect(2, 2, 40, 30)),
        _page_with_inner_rect(3, GridRect(2, 2, 52, 40)),
    ]
    _write_final_jsonl_artifact(
        final_path,
        pages,
        cfg=cfg,
        stage_page_time=2.0,
        complete=True,
    )

    original_text = final_path.read_text(encoding="utf-8")

    rc = purge.main(["--out", str(out_dir), "--page", "2"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Would remove page 2:" in out
    assert (
        f"coverage={calculate_page_coverage(pages[1], cfg):.3f}"
        in out
    )
    assert f"Dry run only: would keep 2 pages in {final_path}" in out
    assert final_path.read_text(encoding="utf-8") == original_text


def test_purge_main_no_dry_run_mutates_file(tmp_path: Path, capsys):
    cfg = Config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_path = out_dir / "final.jsonl"
    pages = [
        _page_with_inner_rect(1, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(2, GridRect(2, 2, 40, 30)),
        _page_with_inner_rect(3, GridRect(2, 2, 52, 40)),
    ]
    _write_final_jsonl_artifact(
        final_path,
        pages,
        cfg=cfg,
        stage_page_time=2.0,
        complete=True,
    )

    rc = purge.main(["--out", str(out_dir), "--no-dry-run", "--page", "2"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Removed page 2:" in out
    assert f"Rewrote {final_path}: kept 2 pages" in out
    rewritten_records, complete, _ = purge.load_final_page_records_from_jsonl(
        final_path, Config()
    )
    assert rewritten_records == [(1, pages[0]), (3, pages[2])]
    assert complete is False


def test_purge_main_supports_page_all(tmp_path: Path, capsys):
    cfg = Config()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    final_path = out_dir / "final.jsonl"
    pages = [
        _page_with_inner_rect(1, GridRect(2, 2, 52, 40)),
        _page_with_inner_rect(2, GridRect(2, 2, 52, 40)),
    ]
    _write_final_jsonl_artifact(
        final_path,
        pages,
        cfg=cfg,
        stage_page_time=2.0,
        complete=True,
    )

    rc = purge.main(["--out", str(out_dir), "--no-dry-run", "--page", "all"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Removed page 1:" in out
    assert "Removed page 2:" in out
    assert f"Rewrote {final_path}: kept 0 pages" in out
    rewritten_records, complete, _ = purge.load_final_page_records_from_jsonl(
        final_path, Config()
    )
    assert rewritten_records == []
    assert complete is False
