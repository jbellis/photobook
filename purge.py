#!/usr/bin/env python3
"""Purge undercovered cached final pages from an out dir."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

from photobook.collage import (
    REFLOW_TARGET_COVERAGE,
    Config,
    PageLayout,
    _write_final_page_records_artifact,
    calculate_page_coverage,
    load_final_page_records_from_jsonl,
)


def filter_qualifying_final_pages(
    page_records: list[tuple[int, PageLayout]], cfg: Config
) -> tuple[list[tuple[int, PageLayout]], list[tuple[int, float]]]:
    kept_pages: list[tuple[int, PageLayout]] = []
    dropped_pages: list[tuple[int, float]] = []
    for page_no, page in page_records:
        coverage = calculate_page_coverage(page, cfg)
        if coverage < REFLOW_TARGET_COVERAGE:
            dropped_pages.append((page_no, coverage))
            continue
        kept_pages.append((page_no, page))
    return kept_pages, dropped_pages


def purge_undercovered_final_pages(
    out_dir: Path, page_no: int | Literal["all"] | None = None
) -> tuple[list[tuple[int, float]], int]:
    final_path = out_dir / "final.jsonl"
    cfg = Config()
    page_records, _, header = load_final_page_records_from_jsonl(final_path, cfg)
    if page_no is None:
        kept_pages, dropped_pages = filter_qualifying_final_pages(page_records, cfg)
    elif page_no == "all":
        kept_pages = []
        dropped_pages = [
            (saved_page_no, calculate_page_coverage(page, cfg))
            for saved_page_no, page in page_records
        ]
    else:
        kept_pages = []
        dropped_pages = []
        for saved_page_no, page in page_records:
            if saved_page_no == page_no:
                dropped_pages.append(
                    (saved_page_no, calculate_page_coverage(page, cfg))
                )
            else:
                kept_pages.append((saved_page_no, page))
    if not dropped_pages:
        return [], len(kept_pages)

    _write_final_page_records_artifact(
        final_path,
        kept_pages,
        cfg=cfg,
        stage_page_time=header.get("stage_page_time"),
        complete=False,
    )
    return dropped_pages, len(kept_pages)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite final.jsonl to delete saved pages "
            f"below REFLOW_TARGET_COVERAGE ({REFLOW_TARGET_COVERAGE:.3f})."
        )
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Out dir containing final.jsonl",
    )
    parser.add_argument(
        "--page",
        type=str,
        default=None,
        help="Delete a specific saved final page entry by page number, or 'all'.",
    )
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Report which pages would be removed without rewriting final.jsonl (default).",
    )
    parser.add_argument(
        "--no-dry-run",
        dest="dry_run",
        action="store_false",
        help="Actually rewrite final.jsonl.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out).expanduser()
    page_arg: int | Literal["all"] | None
    if args.page is None:
        page_arg = None
    elif args.page == "all":
        page_arg = "all"
    else:
        try:
            page_arg = int(args.page)
        except ValueError:
            print(f"Error: --page must be an integer or 'all' (got {args.page!r})", file=sys.stderr)
            return 1
    final_path = out_dir / "final.jsonl"
    cfg = Config()
    try:
        page_records, _, _ = load_final_page_records_from_jsonl(final_path, cfg)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if page_arg is None:
        kept_pages, dropped_pages = filter_qualifying_final_pages(page_records, cfg)
    elif page_arg == "all":
        kept_pages = []
        dropped_pages = [
            (saved_page_no, calculate_page_coverage(page, cfg))
            for saved_page_no, page in page_records
        ]
    else:
        kept_pages = []
        dropped_pages = []
        for saved_page_no, page in page_records:
            if saved_page_no == page_arg:
                dropped_pages.append(
                    (saved_page_no, calculate_page_coverage(page, cfg))
                )
            else:
                kept_pages.append((saved_page_no, page))

    if not dropped_pages:
        action = "would be purged from" if args.dry_run else "purged from"
        print(f"No pages {action} {final_path}")
        return 0

    for dropped_page_no, coverage in dropped_pages:
        verb = "Would remove" if args.dry_run else "Removed"
        print(f"{verb} page {dropped_page_no}: coverage={coverage:.3f}")

    if args.dry_run:
        print(f"Dry run only: would keep {len(kept_pages)} pages in {final_path}")
        return 0

    try:
        dropped_pages, kept_count = purge_undercovered_final_pages(
            out_dir, page_no=page_arg
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    assert dropped_pages
    print(f"Rewrote {final_path}: kept {kept_count} pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
