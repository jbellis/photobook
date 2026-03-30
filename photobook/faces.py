#!/usr/bin/env python3
"""Face detection + Gemini Flash scoring CLI."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors
from google.genai import types
import httpx
from tqdm import tqdm as _tqdm

from photobook.photo import Photo


SUPPORTED_EXTS = {".jpg", ".jpeg"}
DEFAULT_THREADS = 20
FACE_PAD_FRACTION = 0.10
CACHE_VERSION = 8
MIN_FACE_BOX_PX = 0.3
GEMINI_MODEL = "gemini-3.1-flash-lite-preview"
FLASH_TIMEOUT_SECONDS = 20
DEFAULT_BBOX_OUT_DIR = Path.home() / "winhome" / "Downloads" / f"bbox-v{CACHE_VERSION}"


def tqdm(*args, **kwargs):
    return _tqdm(*args, **kwargs)


class ProhibitedContentError(RuntimeError):
    pass


class FlashTimeoutError(RuntimeError):
    pass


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

    existing = (
        os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
        if os.environ.get("LD_LIBRARY_PATH")
        else []
    )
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


def _face_cache_key(path: str, det_size: int, det_thresh: float) -> str:
    resolved = str(Path(path).resolve())
    return f"{resolved}|det_size={int(det_size)}|det_thresh={det_thresh:.6f}"


def _normalize_face_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    w_px: int,
    h_px: int,
) -> tuple[float, float, float, float] | None:
    x1 = min(float(w_px), max(0.0, float(x1)))
    y1 = min(float(h_px), max(0.0, float(y1)))
    x2 = min(float(w_px), max(0.0, float(x2)))
    y2 = min(float(h_px), max(0.0, float(y2)))
    if x2 - x1 <= MIN_FACE_BOX_PX or y2 - y1 <= MIN_FACE_BOX_PX:
        return None
    return (x1, y1, x2, y2)


def _normalize_face_boxes(
    boxes: list[tuple[float, float, float, float]],
    *,
    w_px: int,
    h_px: int,
) -> list[tuple[float, float, float, float]]:
    normalized: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in boxes:
        box = _normalize_face_box(x1, y1, x2, y2, w_px=w_px, h_px=h_px)
        if box is not None:
            normalized.append(box)
    return normalized


def _detect_faces_worker(
    jobs: list[tuple[int, str]],
    gpu_id: int,
    det_size_valid: int,
    det_thresh: float,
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
        img_rgb = np.array(im)
        pad_x = max(1, int(round(w_px * FACE_PAD_FRACTION)))
        pad_y = max(1, int(round(h_px * FACE_PAD_FRACTION)))
        padded_rgb = np.pad(
            img_rgb,
            ((pad_y, pad_y), (pad_x, pad_x), (0, 0)),
            mode="reflect",
        )
        img_bgr = padded_rgb[:, :, ::-1]

        faces = app.get(img_bgr)
        bbs: list[tuple[float, float, float, float]] = []
        for f in faces:
            bb = getattr(f, "bbox", None)
            if bb is None:
                continue
            x1, y1, x2, y2 = map(float, bb)
            x1 -= pad_x
            x2 -= pad_x
            y1 -= pad_y
            y2 -= pad_y
            box = _normalize_face_box(x1, y1, x2, y2, w_px=w_px, h_px=h_px)
            if box is not None:
                bbs.append(box)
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
    uncached_jobs: list[tuple[int, str]] = []
    det_size_valid = (int(det_size) // 32) * 32

    def _probe_cache(
        idx_photo: tuple[int, Photo],
    ) -> tuple[int, bool, int, int, list[tuple[float, float, float, float]]]:
        idx, photo = idx_photo
        p = Path(photo.path)
        st = p.stat()
        key = _face_cache_key(photo.path, det_size_valid, det_thresh)
        rec = records.get(key)
        if rec and st.st_mtime <= cache_mtime and "faces" in rec:
            return (
                idx,
                True,
                int(rec.get("w", 0)),
                int(rec.get("h", 0)),
                [tuple(map(float, bb)) for bb in rec.get("faces", [])],
            )
        return (idx, False, 0, 0, [])

    if photos:
        max_workers = min(DEFAULT_THREADS, len(photos))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for idx, is_cached, w_px, h_px, face_boxes_px in ex.map(
                _probe_cache, enumerate(photos)
            ):
                photo = photos[idx]
                if is_cached:
                    photo.w_px = w_px
                    photo.h_px = h_px
                    photo.face_boxes_px = face_boxes_px
                    if progress is not None:
                        progress.update(1)
                    continue
                uncached_jobs.append((idx, photo.path))

    if not uncached_jobs:
        return

    if not gpus:
        raise ValueError(
            "Face detection requires --gpus for uncached files. "
            "Provide a GPU list like --gpus 0 or --gpus 0,0,1."
        )

    gpu_ids = _parse_gpu_csv(gpus)
    det_key_cache = {
        photo.path: _face_cache_key(photo.path, det_size_valid, det_thresh)
        for _, photo in enumerate(photos)
    }

    shards: list[list[tuple[int, str]]] = [[] for _ in gpu_ids]
    for job in uncached_jobs:
        filename = Path(job[1]).name
        shard_idx = int(hashlib.sha1(filename.encode("utf-8")).hexdigest(), 16) % len(
            shards
        )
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
                records[det_key_cache[photo.path]] = {
                    "w": w_px,
                    "h": h_px,
                    "faces": [list(bb) for bb in bbs],
                    "path": str(Path(photo.path).resolve()),
                    "det_size": det_size_valid,
                    "det_thresh": det_thresh,
                    "pad_fraction": FACE_PAD_FRACTION,
                }
                if progress is not None:
                    progress.update(1)


def _load_json_cache(path: Path) -> tuple[dict[str, Any], float]:
    if not path.exists():
        return {"version": 1, "records": {}}, 0.0
    data = json.loads(path.read_text("utf-8"))
    return data, path.stat().st_mtime


def _save_json_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(data, indent=2, sort_keys=True)
    if path.exists() and path.read_text("utf-8") == rendered:
        return
    path.write_text(rendered, "utf-8")


def _load_score_cache(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out

    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError:
                continue
            key = rec.get("cache_key")
            if isinstance(key, str):
                out[key] = rec

    return out


def load_score_cache(path: Path) -> dict[str, dict[str, Any]]:
    return _load_score_cache(path)


def _append_score_cache_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, sort_keys=True))
        fp.write("\n")


def _default_cache_base(input_dir: Path) -> Path:
    project_key = "".join(
        c if c.isalnum() else "_" for c in str(input_dir.resolve())
    ).strip("_")
    if not project_key:
        project_key = "photobook_faces"
    return Path("~/.cache/photobook").expanduser() / project_key


def default_cache_base(input_dir: Path) -> Path:
    return _default_cache_base(input_dir)


def _versioned_cache_name(stem: str, suffix: str) -> str:
    return f"{stem}.v{CACHE_VERSION}{suffix}"


def versioned_cache_name(stem: str, suffix: str) -> str:
    return _versioned_cache_name(stem, suffix)


def face_cache_path(cache_base: Path) -> Path:
    return cache_base / _versioned_cache_name("faces", ".json")


def score_cache_path(cache_base: Path) -> Path:
    return cache_base / _versioned_cache_name("faces_scores", ".jsonl")


def score_snapshot_path(cache_base: Path) -> Path:
    return cache_base / _versioned_cache_name("faces_scores_snapshot", ".json")


def curated_cache_path(cache_base: Path) -> Path:
    return cache_base / _versioned_cache_name("faces_curated", ".json")


def _cache_dependency_signature(path: Path) -> dict[str, int]:
    if not path.exists():
        return {"mtime_ns": 0, "size": 0}
    st = path.stat()
    return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}


def _curation_cache_metadata(
    *,
    face_cache_path: Path,
    score_path: Path,
    det_size: int,
    det_thresh: float,
    min_face_score: int,
) -> dict[str, Any]:
    return {
        "face_cache": _cache_dependency_signature(face_cache_path),
        "score_cache": _cache_dependency_signature(score_path),
        "det_size": det_size,
        "det_thresh": det_thresh,
        "min_face_score": min_face_score,
    }


def _score_snapshot_metadata(
    *,
    face_cache_path: Path,
    det_size: int,
    det_thresh: float,
) -> dict[str, Any]:
    return {
        "face_cache": _cache_dependency_signature(face_cache_path),
        "det_size": det_size,
        "det_thresh": det_thresh,
    }


def _load_score_snapshot(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "metadata": {}, "records": {}}
    return json.loads(path.read_text("utf-8"))


def _try_load_score_snapshot(
    photos: list[Photo],
    *,
    cache_base: Path,
    det_size: int,
    det_thresh: float,
) -> dict[str, dict[str, Any]] | None:
    cached = _load_score_snapshot(score_snapshot_path(cache_base))
    expected = _score_snapshot_metadata(
        face_cache_path=face_cache_path(cache_base),
        det_size=det_size,
        det_thresh=det_thresh,
    )
    if cached.get("metadata") != expected:
        return None

    records = cached.get("records", {})
    out: dict[str, dict[str, Any]] = {}
    for photo in photos:
        key = _face_cache_key(photo.path, det_size, det_thresh)
        record = records.get(key)
        if record is None:
            return None
        if record.get("signature") != _score_signature(photo, det_size, det_thresh):
            return None
        out[key] = record
    return out


def _save_score_snapshot(
    photos: list[Photo],
    score_cache: dict[str, dict[str, Any]],
    *,
    cache_base: Path,
    det_size: int,
    det_thresh: float,
) -> None:
    records: dict[str, dict[str, Any]] = {}
    for photo in photos:
        key = _face_cache_key(photo.path, det_size, det_thresh)
        record = score_cache.get(key)
        if record is None:
            raise ValueError(f"Missing score cache record for {photo.path}")
        if record.get("signature") != _score_signature(photo, det_size, det_thresh):
            raise ValueError(f"Stale score cache record for {photo.path}")
        records[key] = record

    _save_json_cache(
        score_snapshot_path(cache_base),
        {
            "version": 1,
            "metadata": _score_snapshot_metadata(
                face_cache_path=face_cache_path(cache_base),
                det_size=det_size,
                det_thresh=det_thresh,
            ),
            "records": records,
        },
    )


def _load_curated_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "metadata": {}, "records": {}}
    return json.loads(path.read_text("utf-8"))


def _try_apply_curated_cache(
    photos: list[Photo],
    *,
    cache_base: Path,
    face_cache_path: Path,
    det_size: int,
    det_thresh: float,
    min_face_score: int,
) -> int:
    path = curated_cache_path(cache_base)
    cached = _load_curated_cache(path)
    expected = _curation_cache_metadata(
        face_cache_path=face_cache_path,
        score_path=score_cache_path(cache_base),
        det_size=det_size,
        det_thresh=det_thresh,
        min_face_score=min_face_score,
    )
    if cached.get("metadata") != expected:
        return 0

    records = cached.get("records", {})
    curated_faces: list[list[tuple[float, float, float, float]]] = []
    for photo in photos:
        key = _face_cache_key(photo.path, det_size, det_thresh)
        boxes = records.get(key)
        if boxes is None:
            return 0
        curated_faces.append([tuple(map(float, box)) for box in boxes])

    for photo, boxes in zip(photos, curated_faces):
        photo.face_boxes_px = boxes
    return len(photos)


def _save_curated_cache(
    photos: list[Photo],
    *,
    cache_base: Path,
    face_cache_path: Path,
    det_size: int,
    det_thresh: float,
    min_face_score: int,
) -> None:
    records = {
        _face_cache_key(photo.path, det_size, det_thresh): [
            list(bb) for bb in photo.face_boxes_px
        ]
        for photo in photos
    }
    _save_json_cache(
        curated_cache_path(cache_base),
        {
            "version": 1,
            "metadata": _curation_cache_metadata(
                face_cache_path=face_cache_path,
                score_path=score_cache_path(cache_base),
                det_size=det_size,
                det_thresh=det_thresh,
                min_face_score=min_face_score,
            ),
            "records": records,
        },
    )


def discover_images(input_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in input_dir.rglob("*"):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in SUPPORTED_EXTS:
            files.append(path)
        elif ext:
            print(f"Warning: Skipping non-JPG file: {path}", file=sys.stderr)
    files.sort(key=lambda p: str(p))
    return files


def _build_score_payload(num_faces: int) -> str:
    return (
        "You are reviewing a face detector output for a single JPEG image.\n"
        f"There are exactly {num_faces} proposed face boxes. They are numbered from 1 to {num_faces} "
        "with each number drawn in the upper-left outside each box.\n"
        "Classify each numbered proposal as:\n"
        "- 0: not a face\n"
        "- 1: background face\n"
        "- 2: possibly important secondary face\n"
        "- 3: subject face\n\n"
        f"You must return exactly {num_faces} detection classifications, one for every box number 1 through {num_faces}. "
        "Do not omit any numbered box. Do not invent additional box numbers.\n\n"
        "Then inspect the image and identify any real faces that were not proposed. "
        "Return those as a list called missing_faces with tuple values [description, class]. "
        "Each description must be a short visual description that would let you identify the same face in a second pass. "
        "Do not use quadrant labels in the description. Class must be 1, 2, or 3.\n\n"
        "Return ONLY this exact JSON shape and no markdown:\n"
        "{\n"
        '  "detections": [\n'
        '    {"id": 1, "classification": 3},\n'
        "    ...\n"
        "  ],\n"
        '  "missing_faces": [\n'
        '    ["woman in red hat near stroller", 2],\n'
        "    ...\n"
        "  ]\n"
        "}\n"
    )


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    prompt_feedback = payload.get("promptFeedback", {})
    if prompt_feedback.get("blockReason") == "PROHIBITED_CONTENT":
        raise ProhibitedContentError(
            "Gemini blocked the request with PROHIBITED_CONTENT."
        )

    candidates = payload.get("candidates", [])
    for candidate in candidates:
        parts = candidate.get("content", {}).get("parts", [])
        for part in parts:
            text = part.get("text")
            if isinstance(text, str):
                return text
    finish_reasons = [
        candidate.get("finishReason")
        for candidate in candidates
        if isinstance(candidate, dict)
    ]
    raise ValueError(
        f"Gemini response did not contain text content. finishReason={finish_reasons!r} payload={payload!r}"
    )


def _extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"Could not find JSON object in Gemini output: {text!r}")
    return json.loads(match.group(0))


def _safe_float(v: Any, name: str) -> float:
    as_float = float(v)
    if as_float not in (0.0, 1.0, 2.0, 3.0):
        if as_float % 1 != 0.0:
            raise ValueError(f"{name} must be an integer class 0..3 (got {v!r})")
    return as_float


def _normalize_quadrant_label(value: Any) -> str:
    label = str(value).strip().upper()
    if label not in {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError(f"Invalid quadrant label {value!r}; expected Q1/Q2/Q3/Q4")
    return label


def _normalize_quadrant16_label(value: Any) -> str:
    label = str(value).strip().upper()
    match = re.fullmatch(r"R([1-4])C([1-4])", label)
    if not match:
        raise ValueError(f"Invalid 4x4 quadrant label {value!r}; expected R1C1..R4C4")
    return label


def _normalize_missing_face_description(value: Any) -> str:
    description = str(value).strip()
    if not description:
        raise ValueError("Missing face description must be a non-empty string")
    return description


def _parse_gemini_score_response(
    text: str, num_faces: int
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    payload = _extract_json(text)
    detections_raw = payload.get("detections", [])
    missing_raw = payload.get("missing_faces", [])
    if not isinstance(detections_raw, list):
        raise ValueError(
            f"Expected detections list, got {type(detections_raw).__name__}"
        )
    if not isinstance(missing_raw, list):
        raise ValueError(
            f"Expected missing_faces list, got {type(missing_raw).__name__}"
        )

    detections: dict[int, int] = {}
    for det in detections_raw:
        if not isinstance(det, dict):
            raise ValueError(f"Invalid detection entry: {det!r}")
        det_id = int(det.get("id"))
        cls = int(_safe_float(det.get("classification"), "classification"))
        if cls < 0 or cls > 3:
            raise ValueError(f"Invalid class for detection id {det_id}: {cls}")
        if det_id < 1 or det_id > num_faces:
            raise ValueError(f"Detection id {det_id} out of range 1..{num_faces}")
        detections[det_id] = cls

    missing: list[dict[str, Any]] = []
    for item in missing_raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid missing_faces item: {item!r}")
        desc = _normalize_missing_face_description(item[0])
        cls = int(_safe_float(item[1], "missing_faces classification"))
        if cls < 1 or cls > 3:
            raise ValueError(f"Invalid missing face classification {cls} for {desc!r}")
        missing.append({"description": desc, "classification": cls, "quadrant": ""})

    return detections, missing


def _score_from_classes(
    detections: dict[int, int], missing: list[dict[str, Any]]
) -> tuple[int, int, int, int, int, int]:
    m2 = sum(1 for c in detections.values() if c == 2)
    m3 = sum(1 for c in detections.values() if c == 3)
    fp0 = sum(1 for c in detections.values() if c == 0)
    fn2 = sum(
        1
        for item in missing
        if int(item["classification"]) == 2 and _missing_face_has_localization(item)
    )
    fn3 = sum(
        1
        for item in missing
        if int(item["classification"]) == 3 and _missing_face_has_localization(item)
    )
    score = m2 + (2 * m3) - (2 * fn2) - (4 * fn3) - fp0
    return m2, m3, fn2, fn3, fp0, score


def _bbox_output_path(photo: Photo) -> Path:
    out_dir = DEFAULT_BBOX_OUT_DIR.expanduser()
    digest = hashlib.sha1(str(Path(photo.path).resolve()).encode("utf-8")).hexdigest()[
        :12
    ]
    return out_dir / f"{digest}_{Path(photo.path).name}"


def _detector_padding(w_px: int, h_px: int) -> tuple[int, int]:
    pad_x = max(1, int(round(w_px * FACE_PAD_FRACTION)))
    pad_y = max(1, int(round(h_px * FACE_PAD_FRACTION)))
    return pad_x, pad_y


def quadrant_box(
    w_px: int, h_px: int, quadrant: str
) -> tuple[float, float, float, float]:
    mid_x = w_px / 2.0
    mid_y = h_px / 2.0
    normalized = _normalize_quadrant_label(quadrant)
    if normalized == "Q1":
        return (0.0, 0.0, mid_x, mid_y)
    if normalized == "Q2":
        return (mid_x, 0.0, float(w_px), mid_y)
    if normalized == "Q3":
        return (mid_x, mid_y, float(w_px), float(h_px))
    return (0.0, mid_y, mid_x, float(h_px))


def quadrant16_box(
    w_px: int, h_px: int, quadrant: str
) -> tuple[float, float, float, float]:
    normalized = _normalize_quadrant16_label(quadrant)
    row = int(normalized[1]) - 1
    col = int(normalized[3]) - 1
    cell_w = w_px / 4.0
    cell_h = h_px / 4.0
    x1 = col * cell_w
    y1 = row * cell_h
    return (x1, y1, x1 + cell_w, y1 + cell_h)


def _missing_face_quadrants(item: dict[str, Any]) -> list[str]:
    quadrants = item.get("quadrants")
    if quadrants is None:
        quadrant = str(item.get("quadrant", "")).strip()
        if not quadrant:
            return []
        return [_normalize_quadrant_label(quadrant)]
    if not isinstance(quadrants, list):
        raise ValueError(f"Expected quadrants list, got {type(quadrants).__name__}")
    return [_normalize_quadrant16_label(value) for value in quadrants]


def _missing_face_has_localization(item: dict[str, Any]) -> bool:
    return len(_missing_face_quadrants(item)) > 0


def curate_face_boxes(
    raw_boxes_px: list[tuple[float, float, float, float]],
    *,
    w_px: int,
    h_px: int,
    detections: list[dict[str, Any]] | dict[int, int],
    missing_faces: list[dict[str, Any]] | list[list[Any]] | list[tuple[str, int]],
    min_face_score: int = 1,
) -> list[tuple[float, float, float, float]]:
    if min_face_score < 1 or min_face_score > 3:
        raise ValueError(
            f"min_face_score must be between 1 and 3 inclusive (got {min_face_score})"
        )
    if isinstance(detections, dict):
        detection_map = {int(k): int(v) for k, v in detections.items()}
    else:
        detection_map = {
            int(item["id"]): int(item["classification"]) for item in detections
        }

    curated: list[tuple[float, float, float, float]] = []
    for idx, box in enumerate(raw_boxes_px, start=1):
        if detection_map.get(idx, 0) < min_face_score:
            continue
        curated.append(tuple(map(float, box)))

    quadrants_to_add: set[str] = set()
    for item in missing_faces:
        if isinstance(item, dict):
            if int(item["classification"]) < min_face_score:
                continue
            quadrants_to_add.update(_missing_face_quadrants(item))
            continue
        if int(item[1]) >= min_face_score:
            quadrants_to_add.add(_normalize_quadrant_label(item[0]))
    for quadrant in sorted(quadrants_to_add):
        if re.fullmatch(r"R[1-4]C[1-4]", quadrant):
            curated.append(quadrant16_box(w_px, h_px, quadrant))
        else:
            curated.append(quadrant_box(w_px, h_px, quadrant))
    return curated


def curate_face_boxes_from_record(
    raw_boxes_px: list[tuple[float, float, float, float]],
    *,
    w_px: int,
    h_px: int,
    score_record: dict[str, Any],
    min_face_score: int = 1,
) -> list[tuple[float, float, float, float]]:
    return curate_face_boxes(
        raw_boxes_px,
        w_px=w_px,
        h_px=h_px,
        detections=score_record.get("detections", []),
        missing_faces=score_record.get("missing_faces", []),
        min_face_score=min_face_score,
    )


def apply_flash_curation(
    photos: list[Photo],
    score_cache: dict[str, dict[str, Any]],
    *,
    det_size: int,
    det_thresh: float,
    min_face_score: int,
) -> int:
    applied = 0
    for photo in photos:
        key = _face_cache_key(photo.path, det_size, det_thresh)
        score_record = score_cache.get(key)
        if not score_record:
            continue
        if score_record.get("signature") != _score_signature(
            photo, det_size, det_thresh
        ):
            continue
        photo.face_boxes_px = curate_face_boxes_from_record(
            list(photo.face_boxes_px),
            w_px=photo.w_px,
            h_px=photo.h_px,
            score_record=score_record,
            min_face_score=min_face_score,
        )
        applied += 1
    return applied


def ensure_flash_curation(
    photos: list[Photo],
    score_cache: dict[str, dict[str, Any]],
    *,
    cache_base: Path,
    face_cache_path: Path,
    det_size: int,
    det_thresh: float,
    min_face_score: int,
) -> int:
    cached = _try_apply_curated_cache(
        photos,
        cache_base=cache_base,
        face_cache_path=face_cache_path,
        det_size=det_size,
        det_thresh=det_thresh,
        min_face_score=min_face_score,
    )
    if cached == len(photos):
        return cached

    applied = apply_flash_curation(
        photos,
        score_cache,
        det_size=det_size,
        det_thresh=det_thresh,
        min_face_score=min_face_score,
    )
    _save_curated_cache(
        photos,
        cache_base=cache_base,
        face_cache_path=face_cache_path,
        det_size=det_size,
        det_thresh=det_thresh,
        min_face_score=min_face_score,
    )
    return applied


def resolve_gemini_api_key() -> str:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini API key missing. Set GEMINI_API_KEY or GOOGLE_API_KEY."
        )
    return api_key


def ensure_flash_scores(
    photos: list[Photo],
    *,
    cache_base: Path,
    det_size: int,
    det_thresh: float,
    threads: int,
) -> dict[str, dict[str, Any]]:
    score_path = score_cache_path(cache_base)
    scored_cache = _try_load_score_snapshot(
        photos,
        cache_base=cache_base,
        det_size=det_size,
        det_thresh=det_thresh,
    )
    if scored_cache is None:
        scored_cache = _load_score_cache(score_path)

    to_score: list[Photo] = []
    for photo in photos:
        key = _face_cache_key(photo.path, det_size, det_thresh)
        cached = scored_cache.get(key)
        signature = _score_signature(photo, det_size, det_thresh)
        if cached and cached.get("signature") == signature:
            continue
        to_score.append(photo)

    if to_score:
        api_key = resolve_gemini_api_key()
        with tqdm(total=len(to_score), desc="Faces: score", unit="img") as pbar:
            with ThreadPoolExecutor(max_workers=int(threads)) as ex:
                futures = {
                    ex.submit(
                        _score_photo,
                        photo,
                        det_size,
                        det_thresh,
                        api_key,
                        GEMINI_MODEL,
                    ): photo
                    for photo in to_score
                }
                for fut in as_completed(futures):
                    photo = futures[fut]
                    record = fut.result()
                    bbox_bytes = base64.b64decode(record.pop("bbox_bytes_b64"))
                    bbox_path = Path(record["bbox_path"])
                    try:
                        _write_bbox_overlay(photo, bbox_bytes)
                        scored_cache[record["cache_key"]] = record
                        _append_score_cache_record(score_path, record)
                    except Exception:
                        if bbox_path.exists():
                            bbox_path.unlink()
                        raise
                    pbar.update(1)

    missing_paths: list[str] = []
    for photo in photos:
        key = _face_cache_key(photo.path, det_size, det_thresh)
        cached = scored_cache.get(key)
        signature = _score_signature(photo, det_size, det_thresh)
        if not cached or cached.get("signature") != signature:
            missing_paths.append(photo.path)
    if missing_paths:
        sample = ", ".join(missing_paths[:5])
        raise ValueError(
            f"Flash curation missing for {len(missing_paths)} photos. Sample: {sample}"
        )
    _save_score_snapshot(
        photos,
        scored_cache,
        cache_base=cache_base,
        det_size=det_size,
        det_thresh=det_thresh,
    )
    return scored_cache


def _build_overlay_bytes(
    photo: Photo,
    *,
    include_boxes: bool,
    include_quadrants: bool,
) -> bytes:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    with Image.open(photo.path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")

    w_px, h_px = im.size
    assert w_px > 0 and h_px > 0
    scale = 2048.0 / max(w_px, h_px)
    out_w = int(round(w_px * scale))
    out_h = int(round(h_px * scale))
    im = Image.fromarray(np.array(im), mode="RGB").resize(
        (out_w, out_h), Image.Resampling.LANCZOS
    )

    draw = ImageDraw.Draw(im)
    line_width = max(1, round(scale))
    font_size = max(48, int(round(48 * max(1.0, scale))))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=font_size)
    except OSError:
        font = ImageFont.load_default()

    if include_quadrants:
        grid_font_size = max(20, int(round(font_size * 0.55)))
        try:
            grid_font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=grid_font_size)
        except OSError:
            grid_font = ImageFont.load_default()

        for step in range(1, 4):
            x = int(round((w_px * step / 4.0) * scale))
            y = int(round((h_px * step / 4.0) * scale))
            draw.line([(x, 0), (x, out_h)], fill=(0, 255, 255), width=line_width)
            draw.line([(0, y), (out_w, y)], fill=(0, 255, 255), width=line_width)

        for row in range(4):
            for col in range(4):
                quadrant = f"R{row + 1}C{col + 1}"
                qx = int(round(((col + 0.5) * w_px / 4.0) * scale))
                qy = int(round(((row + 0.5) * h_px / 4.0) * scale))
                text_box = draw.textbbox((0, 0), quadrant, font=grid_font)
                text_w = text_box[2] - text_box[0]
                text_h = text_box[3] - text_box[1]
                label_x = max(0, min(out_w - text_w - 4, qx - (text_w // 2)))
                label_y = max(0, min(out_h - text_h - 4, qy - (text_h // 2)))
                draw.rectangle(
                    [
                        label_x - 2,
                        label_y - 1,
                        label_x + text_w + 2,
                        label_y + text_h + 2,
                    ],
                    fill=(255, 255, 255),
                    outline=(0, 0, 0),
                )
                draw.text((label_x, label_y), quadrant, fill=(0, 0, 0), font=grid_font)

    if include_boxes:
        for idx, (x1, y1, x2, y2) in enumerate(photo.face_boxes_px, start=1):
            sx1 = int(round(x1 * scale))
            sy1 = int(round(y1 * scale))
            sx2 = int(round(x2 * scale))
            sy2 = int(round(y2 * scale))
            draw.rectangle([sx1, sy1, sx2, sy2], outline=(255, 0, 0), width=line_width)

            label = str(idx)
            text_box = draw.textbbox((0, 0), label, font=font)
            text_w = text_box[2] - text_box[0]
            text_h = text_box[3] - text_box[1]
            label_x = sx1 + 2
            label_y = sy1 - text_h - 4
            if label_y < 0:
                label_y = sy2 + 2
                if label_y + text_h > out_h:
                    label_y = max(0, out_h - text_h)
            if label_x + text_w > out_w:
                label_x = max(0, out_w - text_w - 2)

            draw.rectangle(
                [label_x - 2, label_y - 1, label_x + text_w + 2, label_y + text_h + 2],
                fill=(255, 255, 255),
                outline=(0, 0, 0),
            )
            draw.text((label_x, label_y), label, fill=(0, 0, 0), font=font)

    out = io.BytesIO()
    im.save(out, format="JPEG", quality=90)
    return out.getvalue()


def _write_bbox_overlay(photo: Photo, image_bytes: bytes) -> Path:
    out_path = _bbox_output_path(photo)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(image_bytes)
    return out_path


def _missing_box_ids(detections: dict[int, int], num_faces: int) -> list[int]:
    return [idx for idx in range(1, num_faces + 1) if idx not in detections]


def _followup_score_payload(
    num_faces: int, missing_ids: list[int], detections: dict[int, int]
) -> str:
    scored = ", ".join(f"{idx}:{detections[idx]}" for idx in sorted(detections))
    missing = ", ".join(str(idx) for idx in missing_ids)
    return (
        f"You still need to classify {len(missing_ids)} of the {num_faces} numbered boxes.\n"
        f"Already scored boxes: {scored}.\n"
        f"Only classify these missing box numbers: {missing}.\n"
        "Do not repeat already-scored boxes. Do not include missing_faces again.\n"
        "Return ONLY JSON in this shape:\n"
        "{\n"
        '  "detections": [\n'
        '    {"id": 4, "classification": 2}\n'
        "  ]\n"
        "}\n"
    )


def _build_quadrant_payload(missing_faces: list[dict[str, Any]]) -> str:
    count = len(missing_faces)
    descriptions = ", ".join(
        f'"{item["description"]}" (class {int(item["classification"])})'
        for item in missing_faces
    )
    return (
        "You are reviewing the same JPEG image again, now with a 4x4 grid overlaid.\n"
        "The 16 labeled cells are R1C1 through R4C4, where R1 is the top row and C1 is the left column.\n"
        f"Map each of these {count} missing-face descriptions to one or more grid cells: {descriptions}.\n"
        'If a description should not be included after all, return an empty list for "quadrants".\n'
        "If a face spans multiple cells, include every matching cell.\n"
        "Return ONLY JSON in this shape and no markdown:\n"
        "{\n"
        '  "localized_missing_faces": [\n'
        '    {"description": "woman in red hat near stroller", "quadrants": ["R3C4", "R4C4"]},\n'
        '    {"description": "man in far background", "quadrants": []}\n'
        "  ]\n"
        "}\n"
    )


def _parse_quadrant_response(
    text: str,
    missing_faces: list[dict[str, Any]],
) -> dict[str, list[str]]:
    payload = _extract_json(text)
    localized_raw = payload.get("localized_missing_faces", [])
    if not isinstance(localized_raw, list):
        raise ValueError(
            f"Expected localized_missing_faces list, got {type(localized_raw).__name__}"
        )

    expected = {str(item["description"]): [] for item in missing_faces}
    localized: dict[str, list[str]] = {}
    for item in localized_raw:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid localized_missing_faces entry: {item!r}")
        description = _normalize_missing_face_description(item.get("description"))
        if description not in expected:
            raise ValueError(f"Unexpected missing face description {description!r}")
        quadrants_value = item.get("quadrants", [])
        if not isinstance(quadrants_value, list):
            raise ValueError(
                f"Expected quadrants list for {description!r}, got {type(quadrants_value).__name__}"
            )
        localized[description] = [
            _normalize_quadrant16_label(value) for value in quadrants_value
        ]

    if set(localized) != set(expected):
        missing_descriptions = sorted(set(expected) - set(localized))
        raise ValueError(
            f"Missing localized quadrants for descriptions: {missing_descriptions!r}"
        )
    return localized


def _gemini_block_reason_name(value: Any) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name
    if isinstance(value, str):
        return value
    return str(value)


def _extract_gemini_text(response: Any) -> str:
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if (
        _gemini_block_reason_name(getattr(prompt_feedback, "block_reason", None))
        == "PROHIBITED_CONTENT"
    ):
        raise ProhibitedContentError(
            "Gemini blocked the request with PROHIBITED_CONTENT."
        )

    candidates = getattr(response, "candidates", []) or []
    for candidate in candidates:
        if (
            _gemini_block_reason_name(getattr(candidate, "finish_reason", None))
            == "PROHIBITED_CONTENT"
        ):
            raise ProhibitedContentError(
                "Gemini blocked the request with PROHIBITED_CONTENT."
            )

    try:
        text = response.text
    except ValueError:
        finish_reasons = [
            getattr(candidate, "finish_reason", None) for candidate in candidates
        ]
        raise ValueError(
            f"Gemini response did not contain text content. finishReason={finish_reasons!r}"
        ) from None
    if not isinstance(text, str) or not text:
        finish_reasons = [
            getattr(candidate, "finish_reason", None) for candidate in candidates
        ]
        raise ValueError(
            f"Gemini response did not contain text content. finishReason={finish_reasons!r}"
        )
    return text


def _gemini_generate_content(
    api_key: str,
    model: str,
    contents: list[types.Content],
) -> Any:
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=FLASH_TIMEOUT_SECONDS * 1000),
    )
    try:
        return client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(temperature=0.0),
        )
    except httpx.TimeoutException as e:
        raise FlashTimeoutError(
            f"Gemini timed out after {FLASH_TIMEOUT_SECONDS}s for model {model}"
        ) from e
    except errors.ServerError as e:
        if e.code == 504 or e.status == "DEADLINE_EXCEEDED":
            raise FlashTimeoutError(
                f"Gemini timed out after {FLASH_TIMEOUT_SECONDS}s for model {model}"
            ) from e
        raise


def _call_gemini_flash(
    api_key: str,
    model: str,
    photo: Photo,
    detections: list[tuple[float, float, float, float]],
) -> tuple[dict[int, int], list[dict[str, Any]], bytes]:
    image_bytes = _build_overlay_bytes(
        photo,
        include_boxes=True,
        include_quadrants=False,
    )
    contents: list[types.Content] = [
        types.UserContent(
            parts=[
                types.Part.from_text(text=_build_score_payload(len(detections))),
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            ]
        )
    ]

    all_detections: dict[int, int] = {}
    missing_faces: list[dict[str, Any]] = []
    empty_response_retries = 0
    for attempt in range(1, 4):
        response = _gemini_generate_content(
            api_key=api_key,
            model=model,
            contents=contents,
        )

        try:
            output_text = _extract_gemini_text(response)
        except ProhibitedContentError:
            raise
        except ValueError:
            empty_response_retries += 1
            if empty_response_retries >= 3:
                raise
            continue
        parsed_detections, parsed_missing = _parse_gemini_score_response(
            output_text, len(detections)
        )
        for det_id, cls in parsed_detections.items():
            all_detections.setdefault(det_id, cls)
        if attempt == 1:
            missing_faces = parsed_missing

        contents.append(
            types.ModelContent(parts=[types.Part.from_text(text=output_text)])
        )
        missing_ids = _missing_box_ids(all_detections, len(detections))
        if not missing_ids:
            return all_detections, missing_faces, image_bytes

        if attempt == 3:
            raise ValueError(
                f"Gemini omitted box classifications after 3 tries for {photo.path}: missing {missing_ids}"
            )

        contents.append(
            types.UserContent(
                parts=[
                    types.Part.from_text(
                        text=_followup_score_payload(
                            len(detections), missing_ids, all_detections
                        )
                    )
                ]
            )
        )

    raise AssertionError("unreachable")


def _localize_missing_faces(
    api_key: str,
    model: str,
    photo: Photo,
    missing_faces: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    to_localize = [item for item in missing_faces if int(item["classification"]) >= 2]
    if not to_localize:
        return missing_faces

    image_bytes = _build_overlay_bytes(
        photo,
        include_boxes=False,
        include_quadrants=True,
    )
    response = _gemini_generate_content(
        api_key=api_key,
        model=model,
        contents=[
            types.UserContent(
                parts=[
                    types.Part.from_text(text=_build_quadrant_payload(to_localize)),
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                ]
            )
        ],
    )
    localized = _parse_quadrant_response(_extract_gemini_text(response), to_localize)
    out: list[dict[str, Any]] = []
    for item in missing_faces:
        updated = dict(item)
        description = str(item["description"])
        if description in localized:
            updated["quadrants"] = localized[description]
            updated["quadrant"] = ""
        out.append(updated)
    return out


def _score_signature(photo: Photo, det_size: int, det_thresh: float) -> dict[str, Any]:
    return {
        "det_size": det_size,
        "det_thresh": det_thresh,
        "w": photo.w_px,
        "h": photo.h_px,
        "face_count": len(photo.face_boxes_px),
    }


def _score_photo(
    photo: Photo,
    det_size: int,
    det_thresh: float,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    used_raw_fd = False
    try:
        detections, missing, image_bytes = _call_gemini_flash(
            api_key=api_key,
            model=model,
            photo=photo,
            detections=photo.face_boxes_px,
        )
        missing = _localize_missing_faces(
            api_key=api_key,
            model=model,
            photo=photo,
            missing_faces=missing,
        )
    except (ProhibitedContentError, FlashTimeoutError) as e:
        used_raw_fd = True
        failure_reason = (
            "PROHIBITED_CONTENT" if isinstance(e, ProhibitedContentError) else "TIMEOUT"
        )
        detections = {idx: 2 for idx, _box in enumerate(photo.face_boxes_px, start=1)}
        missing = []
        image_bytes = _build_overlay_bytes(
            photo,
            include_boxes=True,
            include_quadrants=False,
        )
    m2, m3, fn2, fn3, fp0, score = _score_from_classes(detections, missing)
    record = {
        "cache_key": _face_cache_key(photo.path, det_size, det_thresh),
        "path": str(Path(photo.path).resolve()),
        "signature": _score_signature(photo, det_size, det_thresh),
        "detections": [
            {"id": i, "classification": c}
            for i, c in sorted(detections.items(), key=lambda item: item[0])
        ],
        "missing_faces": missing,
        "M2": m2,
        "M3": m3,
        "FN2": fn2,
        "FN3": fn3,
        "FP0": fp0,
        "score": score,
        "bbox_path": str(_bbox_output_path(photo)),
        "bbox_bytes_b64": base64.b64encode(image_bytes).decode("ascii"),
    }
    if used_raw_fd:
        record["flash_block_reason"] = failure_reason
        record["used_raw_fd"] = True
    return record


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect faces with InsightFace and score detections with Gemini Flash."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input_dir", type=str, help="Directory containing source photos."
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help="Thread pool size for metadata reading and Gemini scoring.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N images (for quick scoring sanity checks).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU ids for parallel uncached face-detection workers (e.g. 0,0,1,1,1,2).",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=1024,
        help="InsightFace det_size input resolution.",
    )
    parser.add_argument(
        "--det-thresh",
        type=float,
        default=0.2,
        help="InsightFace det_thresh; lower values increase recall and may add false positives.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for detection/meta/scoring cache files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"Input directory does not exist: {input_dir}", file=sys.stderr)
        return 2
    if not input_dir.is_dir():
        print(f"Input path is not a directory: {input_dir}", file=sys.stderr)
        return 2
    if args.threads <= 0:
        print(f"Error: --threads must be >= 1 (got {args.threads})", file=sys.stderr)
        return 2

    paths = discover_images(input_dir)
    if not paths:
        print("No supported images found.", file=sys.stderr)
        return 1

    cache_base = (
        Path(args.cache_dir).expanduser()
        if args.cache_dir
        else _default_cache_base(input_dir)
    )
    cache_base.mkdir(parents=True, exist_ok=True)
    meta_cache_path = cache_base / "meta.json"
    face_cache_path = cache_base / _versioned_cache_name("faces", ".json")
    score_cache_path = cache_base / _versioned_cache_name("faces_scores", ".jsonl")

    meta_cache, meta_mtime = _load_json_cache(meta_cache_path)
    face_cache, face_mtime = _load_json_cache(face_cache_path)
    scored_cache = _load_score_cache(score_cache_path)

    photos = Photo.read_photos(
        paths, max_workers=int(args.threads), cache=meta_cache, cache_mtime=meta_mtime
    )
    if args.limit is not None:
        if args.limit <= 0:
            print(f"Error: --limit must be >= 1 (got {args.limit})", file=sys.stderr)
            return 2
        photos = photos[: args.limit]

    det_size = int(args.det_size)
    det_size_valid = (det_size // 32) * 32
    det_thresh = float(args.det_thresh)

    records = face_cache.setdefault("records", {})
    with tqdm(total=len(photos), desc="Faces: detect", unit="img") as pbar:
        detect_faces(
            photos,
            records,
            cache_mtime=face_mtime,
            gpus=args.gpus,
            det_size=det_size,
            det_thresh=det_thresh,
            progress=pbar,
        )

    _save_json_cache(meta_cache_path, meta_cache)
    _save_json_cache(face_cache_path, face_cache)

    run_records: list[dict[str, Any]] = []
    to_score: list[Photo] = []
    for photo in photos:
        key = _face_cache_key(photo.path, det_size_valid, det_thresh)
        cached = scored_cache.get(key)
        signature = _score_signature(photo, det_size_valid, det_thresh)
        if cached and cached.get("signature") == signature:
            run_records.append(cached)
            continue
        to_score.append(photo)

    if not to_score:
        total_scored = len(run_records)
        total_fp0 = sum(int(record["FP0"]) for record in run_records)
        total_fn2 = sum(int(record["FN2"]) for record in run_records)
        total_fn3 = sum(int(record["FN3"]) for record in run_records)
        total_fn = total_fn2 + total_fn3
        total_score = sum(int(record["score"]) for record in run_records)
        print("No new scoring work. Existing score cache is up to date.")
        print(
            f"Totals: scored={total_scored} skipped=0 "
            f"FP0={total_fp0} FN2={total_fn2} FN3={total_fn3} FN={total_fn} score={total_score}",
            file=sys.stderr,
        )
        return 0

    try:
        api_key = resolve_gemini_api_key()
    except ValueError:
        print(
            "Error: Gemini API key missing. Set GEMINI_API_KEY or GOOGLE_API_KEY.",
            file=sys.stderr,
        )
        return 2

    total_scored = len(run_records)
    total_fp0 = sum(int(record["FP0"]) for record in run_records)
    total_fn2 = sum(int(record["FN2"]) for record in run_records)
    total_fn3 = sum(int(record["FN3"]) for record in run_records)
    total_fn = total_fn2 + total_fn3
    total_score = sum(int(record["score"]) for record in run_records)

    with tqdm(total=len(to_score), desc="Faces: score", unit="img") as pbar:
        with ThreadPoolExecutor(max_workers=int(args.threads)) as ex:
            futures = {
                ex.submit(
                    _score_photo,
                    photo,
                    det_size_valid,
                    det_thresh,
                    api_key,
                    GEMINI_MODEL,
                ): photo
                for photo in to_score
            }
            for fut in as_completed(futures):
                photo = futures[fut]
                record = fut.result()
                bbox_bytes = base64.b64decode(record.pop("bbox_bytes_b64"))
                bbox_path = Path(record["bbox_path"])
                try:
                    _write_bbox_overlay(photo, bbox_bytes)
                    scored_cache[record["cache_key"]] = record
                    _append_score_cache_record(score_cache_path, record)
                except Exception:
                    if bbox_path.exists():
                        bbox_path.unlink()
                    raise
                run_records.append(record)
                total_scored += 1
                total_fp0 += int(record["FP0"])
                total_fn2 += int(record["FN2"])
                total_fn3 += int(record["FN3"])
                total_fn += int(record["FN2"]) + int(record["FN3"])
                total_score += int(record["score"])
                pbar.update(1)
                print(
                    f"{record['path']} score={record['score']} "
                    f"M2={record['M2']} M3={record['M3']} FN2={record['FN2']} FN3={record['FN3']} FP0={record['FP0']}",
                    file=sys.stderr,
                )

    print(
        f"Totals: scored={total_scored} skipped=0 "
        f"FP0={total_fp0} FN2={total_fn2} FN3={total_fn3} FN={total_fn} score={total_score}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
