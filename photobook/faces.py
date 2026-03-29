from __future__ import annotations

import hashlib
import io
import logging
import multiprocessing as mp
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from photobook.photo import Photo


def _ensure_cuda_library_path() -> None:
    candidate_lib_dirs = [
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cudnn"
        / "lib",
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cublas"
        / "lib",
    ]
    existing_dirs = [str(p) for p in candidate_lib_dirs if p.is_dir()]
    if not existing_dirs:
        return

    existing = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if os.environ.get("LD_LIBRARY_PATH") else []
    merged = [*existing_dirs, *existing]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(merged))


def _face_providers(gpu_id: int) -> list[Any]:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        print(
            "CUDAExecutionProvider is not available in this onnxruntime build; "
            "falling back to CPUExecutionProvider for face detection.",
            file=sys.stderr,
        )
        return ["CPUExecutionProvider"]

    return [("CUDAExecutionProvider", {"device_id": gpu_id}), "CPUExecutionProvider"]


def _parse_gpu_csv(gpus: str) -> list[int]:
    gpu_ids = [int(tok.strip()) for tok in gpus.split(",") if tok.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU id")
    return gpu_ids


def _face_cache_key(path: str) -> str:
    return str(Path(path).resolve())


def _detect_faces_worker(
    jobs: list[tuple[int, str]], gpu_id: int, det_size_valid: int, det_thresh: float
) -> list[tuple[int, int, int, list[tuple[float, float, float, float]]]]:
    import cupy as cp
    import numpy as np
    import nvjpeg
    from PIL import Image, ImageOps

    _ensure_cuda_library_path()
    logging.getLogger("insightface").setLevel(logging.ERROR)
    logging.getLogger("onnxruntime").setLevel(logging.ERROR)

    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(providers=_face_providers(gpu_id))

    app.prepare(
        ctx_id=gpu_id,
        det_thresh=det_thresh,
        det_size=(det_size_valid, det_size_valid),
    )
    nj = nvjpeg.NvJpeg()

    out: list[tuple[int, int, int, list[tuple[float, float, float, float]]]] = []
    for idx, path in jobs:
        p = Path(path)
        raw_bytes = p.read_bytes()
        img_gpu = nj.decode(raw_bytes)
        img_np = cp.asnumpy(img_gpu)
        im = Image.fromarray(img_np)
        im = ImageOps.exif_transpose(im).convert("RGB")
        w_px, h_px = im.size
        assert w_px > 0 and h_px > 0
        img_bgr = np.array(im)[:, :, ::-1]

        faces = app.get(img_bgr)
        bbs: list[tuple[float, float, float, float]] = []
        for f in faces:
            bb = getattr(f, "bbox", None)
            if bb is None:
                continue
            x1, y1, x2, y2 = map(float, bb)
            bbs.append((min(w_px, x1), min(h_px, y1), min(w_px, x2), min(h_px, y2)))
        out.append((idx, w_px, h_px, bbs))
    return out


def detect_faces(
    photos: list[Photo],
    records: dict[str, Any],
    *,
    cache_mtime: float,
    gpus: str | None,
    det_size: int,
    det_thresh: float,
    progress: Any | None = None,
) -> None:
    """Populate each photo's face boxes and oriented dimensions using cache + workers."""
    cached = 0
    uncached_jobs: list[tuple[int, str]] = []

    for idx, photo in enumerate(photos):
        p = Path(photo.path)
        st = p.stat()
        key = _face_cache_key(photo.path)
        rec = records.get(key)
        if rec and st.st_mtime <= cache_mtime and "faces" in rec:
            photo.w_px = int(rec.get("w", 0))
            photo.h_px = int(rec.get("h", 0))
            photo.face_boxes_px = [tuple(map(float, bb)) for bb in rec.get("faces", [])]
            cached += 1
            continue
        uncached_jobs.append((idx, photo.path))

    if progress is not None and cached:
        progress.update(cached)

    if not uncached_jobs:
        return

    if not gpus:
        raise ValueError(
            "Face detection requires --gpus for uncached files. "
            "Provide a GPU list like --gpus 0 or --gpus 0,0,1."
        )

    gpu_ids = _parse_gpu_csv(gpus)
    det_size_valid = (int(det_size) // 32) * 32

    shards: list[list[tuple[int, str]]] = [[] for _ in gpu_ids]
    for job in uncached_jobs:
        filename = Path(job[1]).name
        shard_idx = int(hashlib.sha1(filename.encode("utf-8")).hexdigest(), 16) % len(shards)
        shards[shard_idx].append(job)

    with ProcessPoolExecutor(
        max_workers=len(gpu_ids), mp_context=mp.get_context("spawn")
    ) as ex:
        futures = [
            ex.submit(
                _detect_faces_worker, shard, gpu_id, det_size_valid, float(det_thresh)
            )
            for shard, gpu_id in zip(shards, gpu_ids)
            if shard
        ]
        for fut in as_completed(futures):
            for idx, w_px, h_px, bbs in fut.result():
                photo = photos[idx]
                photo.w_px = w_px
                photo.h_px = h_px
                photo.face_boxes_px = bbs
                records[_face_cache_key(photo.path)] = {
                    "w": w_px,
                    "h": h_px,
                    "faces": [list(bb) for bb in bbs],
                }
                if progress is not None:
                    progress.update(1)
