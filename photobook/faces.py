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
from urllib.error import HTTPError
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from tqdm import tqdm as _tqdm

from photobook.photo import Photo


SUPPORTED_EXTS = {".jpg", ".jpeg"}
DEFAULT_THREADS = 20
FACE_PAD_FRACTION = 0.10
CACHE_VERSION = 2
DEFAULT_BBOX_OUT_DIR = Path.home() / "winhome" / "Downloads" / f"bbox-v{CACHE_VERSION}"


def tqdm(*args, **kwargs):
    return _tqdm(*args, **kwargs)


class ProhibitedContentError(RuntimeError):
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
            x1 = min(float(w_px), max(0.0, x1))
            y1 = min(float(h_px), max(0.0, y1))
            x2 = min(float(w_px), max(0.0, x2))
            y2 = min(float(h_px), max(0.0, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            bbs.append((x1, y1, x2, y2))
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
    det_size_valid = (int(det_size) // 32) * 32

    for idx, photo in enumerate(photos):
        p = Path(photo.path)
        st = p.stat()
        key = _face_cache_key(photo.path, det_size_valid, det_thresh)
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
    det_key_cache = {photo.path: _face_cache_key(photo.path, det_size_valid, det_thresh) for _, photo in enumerate(photos)}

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
    path.write_text(json.dumps(data, indent=2, sort_keys=True), "utf-8")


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


def _append_score_cache_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, sort_keys=True))
        fp.write("\n")


def _default_cache_base(input_dir: Path) -> Path:
    project_key = "".join(c if c.isalnum() else "_" for c in str(input_dir.resolve())).strip("_")
    if not project_key:
        project_key = "photobook_faces"
    return Path("~/.cache/photobook").expanduser() / project_key


def _versioned_cache_name(stem: str, suffix: str) -> str:
    return f"{stem}.v{CACHE_VERSION}{suffix}"


def _migrate_cache_file(cache_base: Path, old_name: str, new_name: str) -> Path:
    old_path = cache_base / old_name
    new_path = cache_base / new_name
    if new_path.exists() or not old_path.exists():
        return new_path
    old_path.rename(new_path)
    return new_path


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
        "Class must be 1, 2, or 3.\n\n"
        "Return ONLY this exact JSON shape and no markdown:\n"
        "{\n"
        '  "detections": [\n'
        '    {"id": 1, "classification": 3},\n'
        "    ...\n"
        "  ],\n"
        '  "missing_faces": [\n'
        '    ["description", 2],\n'
        "    ...\n"
        "  ]\n"
        "}\n"
    )


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    prompt_feedback = payload.get("promptFeedback", {})
    if prompt_feedback.get("blockReason") == "PROHIBITED_CONTENT":
        raise ProhibitedContentError("Gemini blocked the request with PROHIBITED_CONTENT.")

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


def _parse_gemini_response(
    text: str, num_faces: int
) -> tuple[dict[int, int], list[tuple[str, int]]]:
    payload = _extract_json(text)
    detections_raw = payload.get("detections", [])
    missing_raw = payload.get("missing_faces", [])
    if not isinstance(detections_raw, list):
        raise ValueError(f"Expected detections list, got {type(detections_raw).__name__}")
    if not isinstance(missing_raw, list):
        raise ValueError(f"Expected missing_faces list, got {type(missing_raw).__name__}")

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

    missing: list[tuple[str, int]] = []
    for item in missing_raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid missing_faces item: {item!r}")
        desc = str(item[0]).strip()
        cls = int(_safe_float(item[1], "missing_faces classification"))
        if cls < 1 or cls > 3:
            raise ValueError(f"Invalid missing face classification {cls} for {desc!r}")
        missing.append((desc, cls))

    return detections, missing


def _candidate_gemini_models(model_name: str) -> list[str]:
    if model_name.endswith("-latest"):
        return [model_name]

    return [model_name, f"{model_name}-latest"]


def _score_from_classes(
    detections: dict[int, int], missing: list[tuple[str, int]]
) -> tuple[int, int, int, int, int, int]:
    m2 = sum(1 for c in detections.values() if c == 2)
    m3 = sum(1 for c in detections.values() if c == 3)
    fp0 = sum(1 for c in detections.values() if c == 0)
    fn2 = sum(1 for _desc, c in missing if c == 2)
    fn3 = sum(1 for _desc, c in missing if c == 3)
    score = m2 + (2 * m3) - (2 * fn2) - (4 * fn3) - fp0
    return m2, m3, fn2, fn3, fp0, score


def _bbox_output_path(photo: Photo) -> Path:
    out_dir = DEFAULT_BBOX_OUT_DIR.expanduser()
    digest = hashlib.sha1(str(Path(photo.path).resolve()).encode("utf-8")).hexdigest()[:12]
    return out_dir / f"{digest}_{Path(photo.path).name}"


def _detector_padding(w_px: int, h_px: int) -> tuple[int, int]:
    pad_x = max(1, int(round(w_px * FACE_PAD_FRACTION)))
    pad_y = max(1, int(round(h_px * FACE_PAD_FRACTION)))
    return pad_x, pad_y


def _build_overlay_bytes(photo: Photo) -> bytes:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    with Image.open(photo.path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")

    w_px, h_px = im.size
    pad_x, pad_y = _detector_padding(w_px, h_px)
    padded_rgb = np.pad(
        np.array(im),
        ((pad_y, pad_y), (pad_x, pad_x), (0, 0)),
        mode="reflect",
    )
    padded_im = Image.fromarray(padded_rgb, mode="RGB")

    padded_w, padded_h = padded_im.size
    scale = 2048.0 / max(padded_w, padded_h)
    out_w = int(round(padded_w * scale))
    out_h = int(round(padded_h * scale))
    im = padded_im.resize((out_w, out_h), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(im)
    line_width = max(1, round(scale))
    font_size = max(24, int(round(24 * max(1.0, scale))))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=font_size)
    except OSError:
        font = ImageFont.load_default()

    for idx, (x1, y1, x2, y2) in enumerate(photo.face_boxes_px, start=1):
        sx1 = int(round((x1 + pad_x) * scale))
        sy1 = int(round((y1 + pad_y) * scale))
        sx2 = int(round((x2 + pad_x) * scale))
        sy2 = int(round((y2 + pad_y) * scale))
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


def _followup_score_payload(num_faces: int, missing_ids: list[int], detections: dict[int, int]) -> str:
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


def _call_gemini_flash(
    api_key: str,
    model: str,
    photo: Photo,
    detections: list[tuple[float, float, float, float]],
) -> tuple[dict[int, int], list[tuple[str, int]], bytes]:
    image_bytes = _build_overlay_bytes(photo)
    contents: list[dict[str, Any]] = [
        {
            "role": "user",
            "parts": [
                {"text": _build_score_payload(len(detections))},
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                },
            ],
        }
    ]

    all_detections: dict[int, int] = {}
    missing_faces: list[tuple[str, int]] = []
    empty_response_retries = 0
    for attempt in range(1, 4):
        payload = {"contents": contents, "generationConfig": {"temperature": 0.0}}

        data: dict[str, Any] | None = None
        last_error: Exception | None = None
        for model_name in _candidate_gemini_models(model):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as fp:
                    data = json.loads(fp.read().decode("utf-8"))
                break
            except HTTPError as e:
                last_error = e
                if e.code == 404:
                    continue
                raise

        if data is None:
            raise RuntimeError(
                f"Gemini model not found for candidates: {_candidate_gemini_models(model)}"
            ) from last_error

        if "error" in data:
            raise ValueError(data["error"])

        try:
            output_text = _extract_gemini_text(data)
        except ProhibitedContentError:
            raise
        except ValueError:
            empty_response_retries += 1
            if empty_response_retries >= 3:
                raise
            continue
        parsed_detections, parsed_missing = _parse_gemini_response(output_text, len(detections))
        for det_id, cls in parsed_detections.items():
            all_detections.setdefault(det_id, cls)
        if attempt == 1:
            missing_faces = parsed_missing

        contents.append({"role": "model", "parts": [{"text": output_text}]})
        missing_ids = _missing_box_ids(all_detections, len(detections))
        if not missing_ids:
            return all_detections, missing_faces, image_bytes

        if attempt == 3:
            raise ValueError(
                f"Gemini omitted box classifications after 3 tries for {photo.path}: missing {missing_ids}"
            )

        contents.append(
            {
                "role": "user",
                "parts": [
                    {
                        "text": _followup_score_payload(
                            len(detections), missing_ids, all_detections
                        )
                    }
                ],
            }
        )

    raise AssertionError("unreachable")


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
    detections, missing, image_bytes = _call_gemini_flash(
        api_key=api_key,
        model=model,
        photo=photo,
        detections=photo.face_boxes_px,
    )
    m2, m3, fn2, fn3, fp0, score = _score_from_classes(detections, missing)
    return {
        "cache_key": _face_cache_key(photo.path, det_size, det_thresh),
        "path": str(Path(photo.path).resolve()),
        "signature": _score_signature(photo, det_size, det_thresh),
        "detections": [
            {"id": i, "classification": c} for i, c in sorted(detections.items(), key=lambda item: item[0])
        ],
        "missing_faces": [[desc, cls] for desc, cls in missing],
        "M2": m2,
        "M3": m3,
        "FN2": fn2,
        "FN3": fn3,
        "FP0": fp0,
        "score": score,
        "bbox_path": str(_bbox_output_path(photo)),
        "bbox_bytes_b64": base64.b64encode(image_bytes).decode("ascii"),
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect faces with InsightFace and score detections with Gemini Flash."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_dir", type=str, help="Directory containing source photos.")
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
        default=1280,
        help="InsightFace det_size input resolution.",
    )
    parser.add_argument(
        "--det-thresh",
        type=float,
        default=0.2,
        help="InsightFace det_thresh; lower values increase recall and may add false positives.",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default="gemini-1.5-flash-latest",
        help="Gemini model name.",
    )
    parser.add_argument(
        "--gemini-api-key",
        type=str,
        default=None,
        help="Gemini API key (defaults to GEMINI_API_KEY or GOOGLE_API_KEY).",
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

    cache_base = Path(args.cache_dir).expanduser() if args.cache_dir else _default_cache_base(input_dir)
    cache_base.mkdir(parents=True, exist_ok=True)
    meta_cache_path = cache_base / "meta.json"
    face_cache_path = _migrate_cache_file(
        cache_base,
        "faces.json",
        _versioned_cache_name("faces", ".json"),
    )
    score_cache_path = _migrate_cache_file(
        cache_base,
        "faces_scores.jsonl",
        _versioned_cache_name("faces_scores", ".jsonl"),
    )

    meta_cache, meta_mtime = _load_json_cache(meta_cache_path)
    face_cache, face_mtime = _load_json_cache(face_cache_path)
    scored_cache = _load_score_cache(score_cache_path)

    photos = Photo.read_photos(paths, max_workers=int(args.threads), cache=meta_cache, cache_mtime=meta_mtime)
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

    api_key = (
        args.gemini_api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    if not api_key:
        print(
            "Error: Gemini API key missing. Set --gemini-api-key or GEMINI_API_KEY / GOOGLE_API_KEY.",
            file=sys.stderr,
        )
        return 2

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

    total_scored = len(run_records)
    total_fp0 = sum(int(record["FP0"]) for record in run_records)
    total_fn2 = sum(int(record["FN2"]) for record in run_records)
    total_fn3 = sum(int(record["FN3"]) for record in run_records)
    total_fn = total_fn2 + total_fn3
    total_score = sum(int(record["score"]) for record in run_records)
    total_skipped = 0

    with tqdm(total=len(to_score), desc="Faces: score", unit="img") as pbar:
        with ThreadPoolExecutor(max_workers=int(args.threads)) as ex:
            futures = {
                ex.submit(
                    _score_photo,
                    photo,
                    det_size_valid,
                    det_thresh,
                    api_key,
                    args.gemini_model,
                ): photo
                for photo in to_score
            }
            for fut in as_completed(futures):
                photo = futures[fut]
                try:
                    record = fut.result()
                except ProhibitedContentError:
                    total_skipped += 1
                    pbar.update(1)
                    print(
                        f"{photo.path} skipped: Gemini returned PROHIBITED_CONTENT",
                        file=sys.stderr,
                    )
                    continue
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
        f"Totals: scored={total_scored} skipped={total_skipped} "
        f"FP0={total_fp0} FN2={total_fn2} FN3={total_fn3} FN={total_fn} score={total_score}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
