from __future__ import annotations

import concurrent.futures
import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Tuple

from tqdm import tqdm as _tqdm

from photobook.rect import (
    GridRect,
    Rect,
    grid_to_inches,
    grid_to_pixels,
    inches_to_grid_ceil,
)


_TQDM_ENABLED = True


def set_tqdm_enabled(enabled: bool) -> None:
    global _TQDM_ENABLED
    _TQDM_ENABLED = bool(enabled)


def tqdm(*args, **kwargs):
    if "disable" not in kwargs:
        kwargs["disable"] = not _TQDM_ENABLED
    return _tqdm(*args, **kwargs)


@dataclass
class Photo:
    id: int
    path: str
    capture_dt: dt.datetime
    day: dt.date

    # Oriented image pixel size (after EXIF transpose)
    w_px: int = 0
    h_px: int = 0

    # Face boxes in oriented pixel coords: (x1,y1,x2,y2)
    face_boxes_px: list[tuple[float, float, float, float]] = field(default_factory=list)

    # Derived sizing / geometry
    face_count: int = 0
    inner_w_px: int = 0
    inner_h_px: int = 0
    inner_w_grid: int = 0
    inner_h_grid: int = 0
    outer_w_grid: int = 0
    outer_h_grid: int = 0
    face_rects_grid: list[GridRect] = field(
        default_factory=list
    )  # in grid units relative to inner top-left

    # Hero crop info (in original pixels, 0 = no crop, use full image)
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0  # 0 means no crop
    crop_h: int = 0

    @property
    def inner_w_in(self) -> float:
        """Inner width in inches (computed from grid units)."""
        return grid_to_inches(self.inner_w_grid)

    @property
    def inner_h_in(self) -> float:
        """Inner height in inches (computed from grid units)."""
        return grid_to_inches(self.inner_h_grid)

    @property
    def outer_w_in(self) -> float:
        """Outer width in inches (computed from grid units)."""
        return grid_to_inches(self.outer_w_grid)

    @property
    def outer_h_in(self) -> float:
        """Outer height in inches (computed from grid units)."""
        return grid_to_inches(self.outer_h_grid)

    @property
    def face_rects_in(self) -> list[Rect]:
        """Face rects in inches (computed from grid units)."""
        return [
            Rect(
                grid_to_inches(fr.x),
                grid_to_inches(fr.y),
                grid_to_inches(fr.w),
                grid_to_inches(fr.h),
            )
            for fr in self.face_rects_grid
        ]

    @staticmethod
    def read_photos(
        paths: list[Path], max_workers: int, cache: dict[str, Any], cache_mtime: float
    ) -> list[Photo]:
        """Multi-thread EXIF capture time read (mostly IO)."""
        out: list[Photo] = []
        records = cache.setdefault("records", {})

        def _one(idx_path: tuple[int, Path]) -> Photo:
            idx, p = idx_path
            path_str = str(p.resolve())
            st = p.stat()

            rec = records.get(path_str)
            if rec and st.st_mtime <= cache_mtime and "capture_dt" in rec:
                cdt = dt.datetime.fromisoformat(rec["capture_dt"])
            else:
                cdt = read_capture_time(p)
                records[path_str] = {"capture_dt": cdt.isoformat()}

            return Photo(id=idx, path=path_str, capture_dt=cdt, day=cdt.date())

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_one, (i, p)) for i, p in enumerate(paths)]
            for f in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="EXIF: capture time",
                unit="img",
            ):
                out.append(f.result())

        out.sort(key=lambda m: (m.capture_dt, m.path))
        for new_id, m in enumerate(out):
            m.id = new_id
        return out

    def detect_faces(
        self,
        app: Any,  # InsightFace app
        nj: Any,  # nvjpeg instance
        records: dict[str, Any],
        cache_mtime: float,
    ) -> Optional[Tuple[Photo, Optional[Any]]]:
        """Detect faces in a single photo, returning (self, bgr_image_if_not_cached)."""
        import cupy as cp
        import numpy as np
        from PIL import Image, ImageOps

        p = Path(self.path)
        st = p.stat()

        cache_key = str(Path(self.path).resolve())
        rec = records.get(cache_key)
        if rec and st.st_mtime <= cache_mtime and "faces" in rec:
            self.w_px = int(rec.get("w", 0))
            self.h_px = int(rec.get("h", 0))
            self.face_boxes_px = [tuple(map(float, bb)) for bb in rec.get("faces", [])]
            return self, None

        raw_bytes = p.read_bytes()
        img_gpu = nj.decode(raw_bytes)
        img_np = cp.asnumpy(img_gpu)

        im = Image.fromarray(img_np)
        im = ImageOps.exif_transpose(im).convert("RGB")

        self.w_px, self.h_px = im.size
        assert self.w_px > 0 and self.h_px > 0

        img_bgr = np.array(im)[:, :, ::-1]

        faces = app.get(img_bgr)
        bbs = []
        for f in faces:
            bb = getattr(f, "bbox", None)
            if bb is None:
                continue
            x1, y1, x2, y2 = map(float, bb)
            bbs.append(
                (
                    min(self.w_px, x1),
                    min(self.h_px, y1),
                    min(self.w_px, x2),
                    min(self.h_px, y2),
                )
            )

        self.face_boxes_px = bbs
        records[cache_key] = {
            "w": self.w_px,
            "h": self.h_px,
            "faces": [list(bb) for bb in bbs],
        }
        return self, None

    def populate_sizes(self, cfg: Any) -> None:
        """Compute target sizes (grid units & pixels) and face rects (grid units)."""
        assert self.w_px > 0 and self.h_px > 0

        page_w = cfg.page_w_in
        page_h = cfg.page_h_in
        max_inner_w = page_w + 2 * cfg.bleed_in
        max_inner_h = page_h + 2 * cfg.bleed_in

        self.face_count = len(self.face_boxes_px)

        if self.face_count <= 1:
            short_in = 3.0
        elif self.face_count == 2:
            short_in = 4.0
        else:
            short_in = 5.0
        short_in *= cfg.scale

        target_short_px = short_in * cfg.dpi
        orig_short_px = float(min(self.w_px, self.h_px))
        s1 = min(1.0, target_short_px / orig_short_px) if orig_short_px > 0 else 1.0

        nominal_w_px = int(round(self.w_px * s1))
        nominal_h_px = int(round(self.h_px * s1))

        inner_w_in_actual = nominal_w_px / cfg.dpi
        inner_h_in_actual = nominal_h_px / cfg.dpi

        # We must fit within max_inner_w/h, BUT we also must ensure that when we
        # convert to grid units via ceiling, we don't exceed the page grid size.
        # Since inches_to_grid_ceil(x) can be up to x + GRID_INCHES, we subtract
        # a small buffer to ensure the ceiling doesn't pop us over the limit.
        grid_safe_w = cfg.page_w_in - 0.001
        grid_safe_h = cfg.page_h_in - 0.001

        s2 = min(
            1.0,
            max_inner_w / inner_w_in_actual,
            max_inner_h / inner_h_in_actual,
            grid_safe_w / inner_w_in_actual,
            grid_safe_h / inner_h_in_actual,
        )
        if s2 < 1.0:
            inner_w_in_actual *= s2
            inner_h_in_actual *= s2
            nominal_w_px = int(round(inner_w_in_actual * cfg.dpi))
            nominal_h_px = int(round(inner_h_in_actual * cfg.dpi))
        face_rects_in_temp = self._faces_for_inner_px(nominal_w_px, nominal_h_px, cfg.dpi)

        if face_rects_in_temp:
            min_x = min(fr.x for fr in face_rects_in_temp)
            min_y = min(fr.y for fr in face_rects_in_temp)
            max_x2 = max(fr.x2 for fr in face_rects_in_temp)
            max_y2 = max(fr.y2 for fr in face_rects_in_temp)
            span_w = max_x2 - min_x
            span_h = max_y2 - min_y

            avail_w = cfg.page_w_in - 2 * cfg.face_safe_in
            avail_h = cfg.page_h_in - 2 * cfg.face_safe_in

            s_face = min(1.0, avail_w / span_w, avail_h / span_h)

            if s_face < 1.0:
                nominal_w_px = int(round(nominal_w_px * s_face))
                nominal_h_px = int(round(nominal_h_px * s_face))

        self._apply_grid_constrained_size(cfg, nominal_w_px, nominal_h_px)

    def _apply_grid_constrained_size(self, cfg: Any, nominal_w_px: int, nominal_h_px: int) -> None:
        """Snap a nominal scaled size onto the optimizer grid via crop/expand."""
        assert nominal_w_px > 0 and nominal_h_px > 0

        primary = self._grid_crop_candidate(cfg, nominal_w_px, nominal_h_px, expand_long_axis=True)
        chosen = primary
        if primary is None:
            chosen = self._grid_crop_candidate(cfg, nominal_w_px, nominal_h_px, expand_long_axis=False)
        else:
            secondary = self._grid_crop_candidate(
                cfg, nominal_w_px, nominal_h_px, expand_long_axis=False
            )
            if primary["forced"] and secondary is not None and not secondary["forced"]:
                chosen = secondary

        if chosen is None or chosen["forced"]:
            chosen = self._force_grid_crop_candidate(cfg, nominal_w_px, nominal_h_px)

        self.inner_w_grid = chosen["target_w_grid"]
        self.inner_h_grid = chosen["target_h_grid"]
        self.inner_w_px = chosen["target_w_px"]
        self.inner_h_px = chosen["target_h_px"]
        self.crop_x = chosen["crop_x"]
        self.crop_y = chosen["crop_y"]
        self.crop_w = chosen["crop_w"]
        self.crop_h = chosen["crop_h"]

        assert (
            self.inner_w_grid <= cfg.page_w_grid
            and self.inner_h_grid <= cfg.page_h_grid
        ), (
            f"Photo {self.path} ({self.inner_w_grid}x{self.inner_h_grid}) exceeds page ({cfg.page_w_grid}x{cfg.page_h_grid})"
        )

        self.outer_w_grid = self.inner_w_grid
        self.outer_h_grid = self.inner_h_grid

        face_rects_in_temp = self._faces_for_crop(
            self.crop_x,
            self.crop_y,
            self.crop_w,
            self.crop_h,
            self.inner_w_px,
            self.inner_h_px,
            cfg.dpi,
        )
        self.face_rects_grid = self._faces_to_grid(face_rects_in_temp)

    def _grid_crop_candidate(
        self,
        cfg: Any,
        nominal_w_px: int,
        nominal_h_px: int,
        *,
        expand_long_axis: bool,
    ) -> Optional[dict[str, Any]]:
        grid_px = grid_to_pixels(1, cfg.dpi)
        assert grid_px > 0

        wide = nominal_w_px >= nominal_h_px
        ceil_w = math.ceil(nominal_w_px / grid_px)
        ceil_h = math.ceil(nominal_h_px / grid_px)
        floor_w = max(1, math.floor(nominal_w_px / grid_px))
        floor_h = max(1, math.floor(nominal_h_px / grid_px))

        if wide:
            target_w_grid = ceil_w if expand_long_axis else floor_w
            target_h_grid = floor_h if expand_long_axis else ceil_h
        else:
            target_w_grid = floor_w if expand_long_axis else ceil_w
            target_h_grid = ceil_h if expand_long_axis else floor_h

        target_w_px = grid_to_pixels(target_w_grid, cfg.dpi)
        target_h_px = grid_to_pixels(target_h_grid, cfg.dpi)
        assert target_w_px > 0 and target_h_px > 0

        source_aspect = self.w_px / float(self.h_px)
        target_aspect = target_w_px / float(target_h_px)

        crop_x = 0
        crop_y = 0
        crop_w = 0
        crop_h = 0
        forced = False

        if abs(target_aspect - source_aspect) <= 1e-9:
            return {
                "target_w_grid": target_w_grid,
                "target_h_grid": target_h_grid,
                "target_w_px": target_w_px,
                "target_h_px": target_h_px,
                "crop_x": 0,
                "crop_y": 0,
                "crop_w": 0,
                "crop_h": 0,
                "forced": False,
                "crop_axis": None,
            }

        if target_aspect > source_aspect:
            crop_axis = "y"
            crop_w = self.w_px
            crop_h = int(self.w_px * target_h_px / float(target_w_px))
            assert crop_h > 0
            if crop_h > self.h_px:
                return None
            crop_offsets = self._choose_crop_offsets_for_axis(
                cfg,
                axis="y",
                total_crop=self.h_px - crop_h,
                target_w_px=target_w_px,
                target_h_px=target_h_px,
            )
            if crop_offsets is None:
                return {
                    "target_w_grid": target_w_grid,
                    "target_h_grid": target_h_grid,
                    "target_w_px": target_w_px,
                    "target_h_px": target_h_px,
                    "crop_x": 0,
                    "crop_y": 0,
                    "crop_w": crop_w,
                    "crop_h": crop_h,
                    "forced": True,
                    "crop_axis": crop_axis,
                }
            crop_y = crop_offsets[0]
        else:
            crop_axis = "x"
            crop_h = self.h_px
            crop_w = int(self.h_px * target_w_px / float(target_h_px))
            assert crop_w > 0
            if crop_w > self.w_px:
                return None
            crop_offsets = self._choose_crop_offsets_for_axis(
                cfg,
                axis="x",
                total_crop=self.w_px - crop_w,
                target_w_px=target_w_px,
                target_h_px=target_h_px,
            )
            if crop_offsets is None:
                return {
                    "target_w_grid": target_w_grid,
                    "target_h_grid": target_h_grid,
                    "target_w_px": target_w_px,
                    "target_h_px": target_h_px,
                    "crop_x": 0,
                    "crop_y": 0,
                    "crop_w": crop_w,
                    "crop_h": crop_h,
                    "forced": True,
                    "crop_axis": crop_axis,
                }
            crop_x = crop_offsets[0]

        return {
            "target_w_grid": target_w_grid,
            "target_h_grid": target_h_grid,
            "target_w_px": target_w_px,
            "target_h_px": target_h_px,
            "crop_x": crop_x,
            "crop_y": crop_y,
            "crop_w": crop_w,
            "crop_h": crop_h,
            "forced": forced,
            "crop_axis": crop_axis,
        }

    def _force_grid_crop_candidate(self, cfg: Any, nominal_w_px: int, nominal_h_px: int) -> dict[str, Any]:
        primary = self._grid_crop_candidate(cfg, nominal_w_px, nominal_h_px, expand_long_axis=True)
        secondary = self._grid_crop_candidate(cfg, nominal_w_px, nominal_h_px, expand_long_axis=False)
        candidates = [candidate for candidate in (primary, secondary) if candidate is not None]
        assert candidates

        best_candidate = candidates[0]
        best_edge = self._best_forced_crop_edge(candidates[0]["crop_axis"])
        best_distance = best_edge[1]
        for candidate in candidates[1:]:
            edge, distance = self._best_forced_crop_edge(candidate["crop_axis"])
            if distance > best_distance:
                best_candidate = candidate
                best_edge = (edge, distance)
                best_distance = distance

        edge_name = best_edge[0]
        crop_x = 0
        crop_y = 0
        crop_w = best_candidate["crop_w"]
        crop_h = best_candidate["crop_h"]
        if best_candidate["crop_axis"] == "x":
            assert crop_w > 0
            total_crop = self.w_px - crop_w
            if edge_name == "right":
                crop_x = 0
            else:
                crop_x = total_crop
        elif best_candidate["crop_axis"] == "y":
            assert crop_h > 0
            total_crop = self.h_px - crop_h
            if edge_name == "bottom":
                crop_y = 0
            else:
                crop_y = total_crop
        else:
            crop_w = 0
            crop_h = 0

        return {
            **best_candidate,
            "crop_x": crop_x,
            "crop_y": crop_y,
            "crop_w": crop_w,
            "crop_h": crop_h,
            "forced": True,
        }

    def _choose_crop_offsets_for_axis(
        self,
        cfg: Any,
        *,
        axis: str,
        total_crop: int,
        target_w_px: int,
        target_h_px: int,
    ) -> Optional[tuple[int, int]]:
        if total_crop <= 0:
            return (0, 0)

        safe_pad_px = cfg.face_safe_in * cfg.dpi
        cap_a, cap_b = self._crop_capacities(axis, safe_pad_px, target_w_px, target_h_px)
        lower_a = max(0, total_crop - cap_b)
        upper_a = min(cap_a, total_crop)
        if lower_a > upper_a:
            return None

        ideal_a = total_crop // 2
        crop_a = min(max(ideal_a, lower_a), upper_a)
        crop_b = total_crop - crop_a
        return crop_a, crop_b

    def _crop_capacities(
        self,
        axis: str,
        safe_pad_px: float,
        target_w_px: int,
        target_h_px: int,
    ) -> tuple[int, int]:
        if not self.face_boxes_px:
            span = self.h_px if axis == "y" else self.w_px
            return span, span

        if axis == "y":
            scale = target_w_px / float(self.w_px)
            safe_pad_source = safe_pad_px / scale
            first_cap = min((y1 - safe_pad_source) for _x1, y1, _x2, _y2 in self.face_boxes_px)
            second_cap = min(
                (self.h_px - (y2 + safe_pad_source))
                for _x1, _y1, _x2, y2 in self.face_boxes_px
            )
        else:
            scale = target_h_px / float(self.h_px)
            safe_pad_source = safe_pad_px / scale
            first_cap = min((x1 - safe_pad_source) for x1, _y1, _x2, _y2 in self.face_boxes_px)
            second_cap = min(
                (self.w_px - (x2 + safe_pad_source))
                for _x1, _y1, x2, _y2 in self.face_boxes_px
            )

        return max(0, math.floor(first_cap)), max(0, math.floor(second_cap))

    def _best_forced_crop_edge(self, crop_axis: Optional[str]) -> tuple[str, float]:
        if crop_axis == "x":
            edges = (
                ("left", min(((x1 + x2) / 2.0) for x1, _y1, x2, _y2 in self.face_boxes_px)),
                (
                    "right",
                    min((self.w_px - ((x1 + x2) / 2.0)) for x1, _y1, x2, _y2 in self.face_boxes_px),
                ),
            )
        elif crop_axis == "y":
            edges = (
                ("top", min(((y1 + y2) / 2.0) for _x1, y1, _x2, y2 in self.face_boxes_px)),
                (
                    "bottom",
                    min((self.h_px - ((y1 + y2) / 2.0)) for _x1, y1, _x2, y2 in self.face_boxes_px),
                ),
            )
        else:
            return "left", float("inf")

        edge_order = {"left": 0, "top": 1, "right": 2, "bottom": 3}
        return max(edges, key=lambda item: (item[1], -edge_order[item[0]]))

    def _faces_for_inner_px(self, iw_px: int, ih_px: int, dpi: int) -> list[Rect]:
        """Compute face rects in inches for the given inner pixel dimensions."""
        scale_x = iw_px / float(self.w_px) if self.w_px > 0 else 1.0
        scale_y = ih_px / float(self.h_px) if self.h_px > 0 else 1.0
        out: list[Rect] = []
        for x1, y1, x2, y2 in self.face_boxes_px:
            fx = (x1 * scale_x) / dpi
            fy = (y1 * scale_y) / dpi
            fw = ((x2 - x1) * scale_x) / dpi
            fh = ((y2 - y1) * scale_y) / dpi
            if fw > 0.001 and fh > 0.001:
                out.append(Rect(fx, fy, fw, fh))
        return out

    def _faces_for_crop(
        self,
        crop_x: int,
        crop_y: int,
        crop_w: int,
        crop_h: int,
        iw_px: int,
        ih_px: int,
        dpi: int,
    ) -> list[Rect]:
        """Compute face rects for a cropped render target."""
        out: list[Rect] = []
        if crop_w > 0 and crop_h > 0:
            scale_x = iw_px / float(crop_w)
            scale_y = ih_px / float(crop_h)
            for x1, y1, x2, y2 in self.face_boxes_px:
                fx1 = max(0.0, x1 - crop_x)
                fy1 = max(0.0, y1 - crop_y)
                fx2 = min(float(crop_w), x2 - crop_x)
                fy2 = min(float(crop_h), y2 - crop_y)
                if fx2 <= fx1 or fy2 <= fy1:
                    continue
                out.append(
                    Rect(
                        (fx1 * scale_x) / dpi,
                        (fy1 * scale_y) / dpi,
                        ((fx2 - fx1) * scale_x) / dpi,
                        ((fy2 - fy1) * scale_y) / dpi,
                    )
                )
            return out

        return self._faces_for_inner_px(iw_px, ih_px, dpi)

    def _faces_to_grid(self, face_rects_in: list[Rect]) -> list[GridRect]:
        """Convert face rects from inches to grid units using ceiling."""
        from photobook.rect import GRID_INCHES

        out: list[GridRect] = []
        for fr in face_rects_in:
            # Use floor for position, ceiling for dimensions to ensure coverage.
            # Floor of x/GRID_INCHES is standard int division.
            gx = int(fr.x / GRID_INCHES)
            gy = int(fr.y / GRID_INCHES)
            # Ceiling for width/height to ensure face is fully covered
            gw = inches_to_grid_ceil(fr.w)
            gh = inches_to_grid_ceil(fr.h)
            out.append(GridRect(gx, gy, gw, gh))
        return out


def _parse_exif_dt(value: Any) -> dt.datetime:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    value = value.strip()
    return dt.datetime.strptime(value, "%Y:%m:%d %H:%M:%S")


def read_capture_time(path: Path) -> dt.datetime:
    import exifread

    with open(path, "rb") as f:
        tags = exifread.process_file(f, details=False)
        tag_keys = ["EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"]
        for key in tag_keys:
            val = tags.get(key)
            if val:
                return _parse_exif_dt(str(val))
    return dt.datetime.fromtimestamp(path.stat().st_mtime)
