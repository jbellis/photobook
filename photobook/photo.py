from __future__ import annotations

import concurrent.futures
import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Tuple

from tqdm import tqdm as _tqdm

from photobook.rect import GridRect, Rect, grid_to_inches, inches_to_grid_ceil


def tqdm(*args, **kwargs):
    kwargs["disable"] = True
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
        max_inner_w = page_w + 2 * cfg.bleed_in - 2 * cfg.margin_in
        max_inner_h = page_h + 2 * cfg.bleed_in - 2 * cfg.margin_in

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

        self.inner_w_px = int(round(self.w_px * s1))
        self.inner_h_px = int(round(self.h_px * s1))

        inner_w_in_actual = self.inner_w_px / cfg.dpi
        inner_h_in_actual = self.inner_h_px / cfg.dpi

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
            self.inner_w_px = int(round(inner_w_in_actual * cfg.dpi))
            self.inner_h_px = int(round(inner_h_in_actual * cfg.dpi))
        face_rects_in_temp = self._faces_for_inner_px(
            self.inner_w_px, self.inner_h_px, cfg.dpi
        )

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
                self.inner_w_px = int(round(self.inner_w_px * s_face))
                self.inner_h_px = int(round(self.inner_h_px * s_face))
                face_rects_in_temp = self._faces_for_inner_px(
                    self.inner_w_px, self.inner_h_px, cfg.dpi
                )

        # Convert pixel dimensions to grid units using ceiling (bounding box)
        self.inner_w_grid = inches_to_grid_ceil(self.inner_w_px / cfg.dpi)
        self.inner_h_grid = inches_to_grid_ceil(self.inner_h_px / cfg.dpi)

        # Ensure the photo fits within the physical page area.
        assert (
            self.inner_w_grid <= cfg.page_w_grid
            and self.inner_h_grid <= cfg.page_h_grid
        ), (
            f"Photo {self.path} ({self.inner_w_grid}x{self.inner_h_grid}) exceeds page ({cfg.page_w_grid}x{cfg.page_h_grid})"
        )

        # Outer dimensions include margin on all sides
        # Robustly handle Config vs MockConfig
        margin_grid = getattr(
            cfg, "margin_grid", inches_to_grid_ceil(getattr(cfg, "margin_in", 0.25))
        )
        self.outer_w_grid = self.inner_w_grid + 2 * margin_grid
        self.outer_h_grid = self.inner_h_grid + 2 * margin_grid

        # Convert face rects to grid units using ceiling for safety
        self.face_rects_grid = self._faces_to_grid(face_rects_in_temp)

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
