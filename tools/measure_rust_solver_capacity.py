from __future__ import annotations

import argparse
import datetime as dt
import time

from photobook.collage import Config, _solve_single_page_pool_fit_only, _solve_single_page_with_budget
from photobook.photo import Photo
from photobook import rust_solver


def make_photo(photo_id: int, width_in: float = 5.0, height_in: float = 3.0) -> Photo:
    capture_dt = dt.datetime(2024, 1, 1, 12, 0, photo_id)
    dpi = 300
    photo = Photo(
        id=photo_id,
        path=f"/synthetic/{photo_id:04d}.jpg",
        capture_dt=capture_dt,
        day=capture_dt.date(),
        w_px=int(round(width_in * dpi)),
        h_px=int(round(height_in * dpi)),
        face_boxes_px=[],
    )
    cfg = Config()
    photo.populate_sizes(cfg)
    return photo


def measure(limit: int, budget: float) -> None:
    rust_solver.load_native_module()
    photos = [make_photo(idx) for idx in range(limit)]

    best_final = 0
    best_pool = 0
    for count in range(1, limit + 1):
        subset = photos[:count]

        final_cfg = Config(page_time=budget)
        start = time.perf_counter()
        final_pages = _solve_single_page_with_budget(subset, final_cfg)
        final_elapsed = time.perf_counter() - start
        if final_pages and len(final_pages[0].placements) == count and final_elapsed <= budget:
            best_final = count

        pool_cfg = Config(page_time=budget)
        start = time.perf_counter()
        pool_result = _solve_single_page_pool_fit_only(
            subset,
            pool_cfg,
            seed=1,
            require_all=True,
        )
        pool_elapsed = time.perf_counter() - start
        if pool_result is not None and len(pool_result.page.placements) == count and pool_elapsed <= budget:
            best_pool = count

        print(
            f"n={count:02d} "
            f"final_full={best_final >= count} final_t={final_elapsed:.3f}s "
            f"pool_full={best_pool >= count} pool_t={pool_elapsed:.3f}s"
        )

    print(f"largest final full solve within {budget:.1f}s: {best_final}")
    print(f"largest pool full solve within {budget:.1f}s: {best_pool}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--budget", type=float, default=10.0)
    args = parser.parse_args()
    measure(args.limit, args.budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
