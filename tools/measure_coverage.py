#!/usr/bin/env python3
"""Calculate page coverage metrics from a layout JSON file."""

import argparse
import json
import sys

from photobook.rect import GridRect

PAGE_W_GRID = 56
PAGE_H_GRID = 44
PAGE_MARGIN_GRID = 1


def calculate_page_coverage(page: dict, live_area: GridRect) -> tuple[float, int, int]:
    """Calculate coverage metrics for a single page.

    Returns:
        Tuple of (coverage_percent, unused_area, photo_count)
    """
    placements = page.get("placements", [])
    photo_count = len(placements)

    # Use a grid to calculate the union of all placement areas within the live area
    grid = [[False for _ in range(PAGE_W_GRID)] for _ in range(PAGE_H_GRID)]

    for placement in placements:
        inner = placement["inner_grid"]
        rect = GridRect(inner["x"], inner["y"], inner["w"], inner["h"])
        visible = rect.intersection(live_area)
        if visible:
            for y in range(visible.y, visible.y2):
                for x in range(visible.x, visible.x2):
                    grid[y][x] = True

    total_visible_area = 0
    for y in range(live_area.y, live_area.y2):
        for x in range(live_area.x, live_area.x2):
            if grid[y][x]:
                total_visible_area += 1

    coverage_percent = (total_visible_area / live_area.area) * 100
    unused_area = live_area.area - total_visible_area

    return coverage_percent, unused_area, photo_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate page coverage metrics from a layout JSON file."
    )
    parser.add_argument("layout_json", help="Path to the layout JSON file")
    parser.add_argument(
        "--terminal-pages",
        help="Comma-separated list of terminal page indices (1-indexed)",
        type=str,
    )
    args = parser.parse_args()

    with open(args.layout_json) as f:
        layout = json.load(f)

    terminal_indices = set()
    # Priority: 1. group_boundaries in JSON, 2. --terminal-pages flag, 3. Default (last page)
    if "group_boundaries" in layout:
        # group_boundaries are 0-indexed in JSON, convert to 1-indexed
        terminal_indices = {idx + 1 for idx in layout["group_boundaries"]}
    elif args.terminal_pages:
        try:
            terminal_indices = {int(p.strip()) for p in args.terminal_pages.split(",")}
        except ValueError:
            print("Error: --terminal-pages must be comma-separated integers.")
            sys.exit(1)

    live_area = GridRect(
        PAGE_MARGIN_GRID,
        PAGE_MARGIN_GRID,
        PAGE_W_GRID - 2 * PAGE_MARGIN_GRID,
        PAGE_H_GRID - 2 * PAGE_MARGIN_GRID,
    )

    pages = layout["pages"]

    print("Page  Coverage  Unused  Photos  Type")

    non_terminal_coverages = []
    terminal_coverages = []

    for i, page in enumerate(pages, start=1):
        coverage_percent, unused_area, photo_count = calculate_page_coverage(
            page, live_area
        )

        is_terminal = i in terminal_indices
        if not terminal_indices and i == len(pages):
            # Maintain backward compatibility if no flag or JSON boundaries provided: last page is terminal
            is_terminal = True

        type_str = "Terminal" if is_terminal else ""
        if is_terminal:
            terminal_coverages.append(coverage_percent)
        else:
            non_terminal_coverages.append(coverage_percent)

        print(
            f"{i:4d}    {coverage_percent:5.1f}%   {unused_area:5d}      {photo_count:2d}    {type_str}"
        )

    print("\n--- Summary Statistics ---")
    if non_terminal_coverages:
        avg_nt = sum(non_terminal_coverages) / len(non_terminal_coverages)
        min_nt = min(non_terminal_coverages)
        max_nt = max(non_terminal_coverages)
        print(f"Non-terminal pages average: {avg_nt:5.1f}%")
        print(f"Non-terminal pages min:     {min_nt:5.1f}%")
        print(f"Non-terminal pages max:     {max_nt:5.1f}%")
    else:
        print("No non-terminal pages found.")

    if terminal_coverages:
        avg_t = sum(terminal_coverages) / len(terminal_coverages)
        print(f"Terminal pages average:     {avg_t:5.1f}%")


if __name__ == "__main__":
    main()
