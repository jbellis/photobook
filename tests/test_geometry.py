from photobook.rect import (
    Rect,
    GridRect,
    GRID_INCHES,
    inches_to_grid,
    inches_to_grid_ceil,
    grid_to_inches,
    grid_to_pixels,
    pixels_to_grid_ceil,
)
from photobook.collage import (
    clamp,
    rect_intersects_or_touches,
    _merge_intervals,
    add_interval,
    interval_union_length,
    interval_delta,
    interval_complement,
)


def test_rect_intersection():
    r1 = Rect(0, 0, 10, 10)
    r2 = Rect(5, 5, 10, 10)
    assert r1.intersection_area(r2) == 25.0
    assert not r1.intersects(Rect(11, 0, 1, 1))


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-1, 0, 10) == 0
    assert clamp(11, 0, 10) == 10


def test_rect_intersects_or_touches():
    assert rect_intersects_or_touches(Rect(0, 0, 10, 10), Rect(10, 0, 1, 1)) is True
    assert rect_intersects_or_touches(Rect(0, 0, 10, 10), Rect(10.01, 0, 1, 1)) is False


# ---------------------- GridRect Tests ----------------------


def test_grid_rect_construction():
    r = GridRect(1, 2, 10, 20)
    assert r.x == 1
    assert r.y == 2
    assert r.w == 10
    assert r.h == 20


def test_grid_rect_invalid_dimensions():
    import pytest

    with pytest.raises(ValueError):
        GridRect(0, 0, 0, 5)
    with pytest.raises(ValueError):
        GridRect(0, 0, 5, 0)
    with pytest.raises(ValueError):
        GridRect(0, 0, -1, 5)


def test_grid_rect_properties():
    r = GridRect(2, 3, 10, 20)
    assert r.area == 200
    assert r.x2 == 12
    assert r.y2 == 23


def test_grid_rect_intersection_overlapping():
    r1 = GridRect(0, 0, 10, 10)
    r2 = GridRect(5, 5, 10, 10)
    inter = r1.intersection(r2)
    assert inter is not None
    assert inter.x == 5
    assert inter.y == 5
    assert inter.w == 5
    assert inter.h == 5
    assert r1.intersection_area(r2) == 25
    assert r1.intersects(r2) is True


def test_grid_rect_intersection_non_overlapping():
    r1 = GridRect(0, 0, 10, 10)
    r2 = GridRect(20, 20, 5, 5)
    assert r1.intersection(r2) is None
    assert r1.intersection_area(r2) == 0
    assert r1.intersects(r2) is False


def test_grid_rect_intersection_adjacent():
    # Adjacent rectangles (touching but not overlapping)
    r1 = GridRect(0, 0, 10, 10)
    r2 = GridRect(10, 0, 10, 10)  # Shares edge at x=10
    assert r1.intersection(r2) is None
    assert r1.intersection_area(r2) == 0
    assert r1.intersects(r2) is False


def test_grid_rect_expanded():
    r = GridRect(5, 5, 10, 10)
    expanded = r.expanded(2)
    assert expanded.x == 3
    assert expanded.y == 3
    assert expanded.w == 14
    assert expanded.h == 14


def test_grid_rect_expanded_negative_invalid():
    import pytest

    r = GridRect(5, 5, 2, 2)
    # Expanding by -2 would result in w=h=-2 which is invalid
    with pytest.raises(ValueError):
        r.expanded(-2)


def test_grid_rect_contained_in():
    outer = GridRect(0, 0, 20, 20)
    inner = GridRect(5, 5, 5, 5)
    assert inner.contained_in(outer) is True
    assert outer.contained_in(inner) is False

    # Exactly on boundary
    edge = GridRect(0, 0, 20, 20)
    assert edge.contained_in(outer) is True

    # Partially outside
    partial = GridRect(15, 15, 10, 10)
    assert partial.contained_in(outer) is False


def test_grid_rect_contains_point():
    r = GridRect(10, 20, 5, 5)

    # Center
    assert r.contains_point(12, 22) is True

    # Top-left corner (inclusive)
    assert r.contains_point(10, 20) is True

    # Bottom-right corner (exclusive)
    assert r.contains_point(15, 25) is False

    # Edge (exclusive boundary)
    assert r.contains_point(15, 22) is False
    assert r.contains_point(12, 25) is False

    # Outside
    assert r.contains_point(0, 0) is False
    assert r.contains_point(10, 19) is False
    assert r.contains_point(9, 20) is False


# ---------------------- Conversion Function Tests ----------------------


def test_inches_to_grid():
    # Exact grid-aligned values
    assert inches_to_grid(0.25) == 1
    assert inches_to_grid(0.5) == 2
    assert inches_to_grid(1.0) == 4
    assert inches_to_grid(0.0) == 0

    # Rounding (nearest)
    assert inches_to_grid(0.24) == 1  # rounds to 0.25
    assert inches_to_grid(0.12) == 0  # rounds to 0.0
    assert inches_to_grid(0.13) == 1  # rounds to 0.25 (0.13/0.25=0.52 -> rounds to 1)


def test_inches_to_grid_ceil():
    assert inches_to_grid_ceil(0.25) == 1
    assert inches_to_grid_ceil(0.26) == 2  # ceiling
    assert inches_to_grid_ceil(0.01) == 1  # ceiling of any positive
    assert inches_to_grid_ceil(0.5) == 2
    assert inches_to_grid_ceil(1.0) == 4


def test_grid_to_inches():
    assert grid_to_inches(0) == 0.0
    assert grid_to_inches(1) == 0.25
    assert grid_to_inches(4) == 1.0
    assert grid_to_inches(8) == 2.0


def test_grid_to_pixels():
    # At 300 DPI: 1 grid unit = 0.25 inches = 75 pixels
    assert grid_to_pixels(1, 300) == 75
    assert grid_to_pixels(4, 300) == 300
    assert grid_to_pixels(0, 300) == 0

    # At 72 DPI: 1 grid unit = 0.25 inches = 18 pixels
    assert grid_to_pixels(1, 72) == 18
    assert grid_to_pixels(4, 72) == 72


def test_pixels_to_grid_ceil():
    # At 300 DPI
    assert pixels_to_grid_ceil(75, 300) == 1  # exactly 0.25 inches
    assert pixels_to_grid_ceil(76, 300) == 2  # slightly more -> ceiling
    assert pixels_to_grid_ceil(300, 300) == 4  # 1.0 inches
    assert pixels_to_grid_ceil(1, 300) == 1  # any positive -> at least 1


def test_conversion_round_trip_grid_aligned():
    # For grid-aligned values, round-trip should be exact
    for grid_units in [0, 1, 2, 4, 8, 16, 44]:
        inches = grid_to_inches(grid_units)
        back = inches_to_grid(inches)
        assert back == grid_units, f"Round-trip failed for {grid_units}"


def test_conversion_round_trip_inches():
    # For grid-aligned inch values
    for inches in [0.0, 0.25, 0.5, 1.0, 2.0, 3.5, 11.0]:
        grid = inches_to_grid(inches)
        back = grid_to_inches(grid)
        assert abs(back - inches) < 0.001, f"Round-trip failed for {inches}"


def test_grid_inches_constant():
    assert GRID_INCHES == 0.25


def test_intervals():
    # _merge_intervals
    assert _merge_intervals([(0, 2), (1, 3), (5, 6)]) == [(0, 3), (5, 6)]

    # add_interval
    assert add_interval([(0, 2)], (1, 4)) == [(0, 4)]
    assert add_interval([(0, 1), (5, 6)], (2, 3)) == [(0, 1), (2, 3), (5, 6)]

    # interval_union_length
    assert interval_union_length([(0, 2), (1, 3)]) == 3.0

    # interval_delta
    assert interval_delta([(0, 5)], (3, 8)) == 3.0
    assert interval_delta([(0, 10)], (2, 5)) == 0.0
    assert interval_delta([], (0, 10)) == 10.0

    # interval_complement
    assert interval_complement([(2, 5)], 0, 10) == [(0, 2), (5, 10)]
