import datetime as dt
import json
import time
from pathlib import Path

import httpx
import pytest

from photobook import collage, faces
from photobook.photo import Photo


def make_photo(
    *,
    path: str = "/tmp/test.jpg",
    face_boxes_px: list[tuple[float, float, float, float]] | None = None,
) -> Photo:
    capture_dt = dt.datetime(2024, 1, 1, 12, 0, 0)
    return Photo(
        id=0,
        path=path,
        capture_dt=capture_dt,
        day=capture_dt.date(),
        w_px=400,
        h_px=200,
        face_boxes_px=face_boxes_px or [],
    )


def test_curate_face_boxes_filters_by_min_face_score() -> None:
    curated = faces.curate_face_boxes(
        [(0, 0, 10, 10), (10, 10, 20, 20), (20, 20, 30, 30)],
        w_px=400,
        h_px=200,
        detections=[
            {"id": 1, "classification": 1},
            {"id": 2, "classification": 2},
            {"id": 3, "classification": 3},
        ],
        missing_faces=[
            {"description": "background", "classification": 1, "quadrant": ""},
            {
                "description": "kid on right",
                "classification": 2,
                "quadrants": ["R1C3", "R1C4"],
            },
            {
                "description": "main face lower right",
                "classification": 3,
                "quadrants": ["R4C4"],
            },
        ],
        min_face_score=2,
    )

    assert curated == [
        (10.0, 10.0, 20.0, 20.0),
        (20.0, 20.0, 30.0, 30.0),
        faces.quadrant16_box(400, 200, "R1C3"),
        faces.quadrant16_box(400, 200, "R1C4"),
        faces.quadrant16_box(400, 200, "R4C4"),
    ]


def test_score_photo_falls_back_to_raw_fd_for_prohibited_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = make_photo(
        face_boxes_px=[(1, 2, 3, 4), (5, 6, 7, 8)],
    )

    def fake_call_gemini_flash(**_kwargs):
        raise faces.ProhibitedContentError("blocked")

    monkeypatch.setattr(faces, "_call_gemini_flash", fake_call_gemini_flash)
    monkeypatch.setattr(
        faces,
        "_build_overlay_bytes",
        lambda _photo, **_kwargs: b"overlay",
    )
    monkeypatch.setattr(
        faces, "_bbox_output_path", lambda _photo: faces.Path("/tmp/bbox.jpg")
    )

    record = faces._score_photo(
        photo,
        det_size=1024,
        det_thresh=0.2,
        api_key="test",
        model="model",
    )

    assert record["used_raw_fd"] is True
    assert record["flash_block_reason"] == "PROHIBITED_CONTENT"
    assert record["detections"] == [
        {"id": 1, "classification": 2},
        {"id": 2, "classification": 2},
    ]
    assert record["missing_faces"] == []
    assert record["M2"] == 2
    assert record["M3"] == 0
    assert record["FN2"] == 0
    assert record["FN3"] == 0
    assert record["FP0"] == 0
    assert record["score"] == 2


def test_score_photo_falls_back_to_raw_fd_for_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = make_photo(
        face_boxes_px=[(1, 2, 3, 4), (5, 6, 7, 8)],
    )

    def fake_call_gemini_flash(**_kwargs):
        raise faces.FlashTimeoutError("timed out")

    monkeypatch.setattr(faces, "_call_gemini_flash", fake_call_gemini_flash)
    monkeypatch.setattr(
        faces,
        "_build_overlay_bytes",
        lambda _photo, **_kwargs: b"overlay",
    )
    monkeypatch.setattr(
        faces, "_bbox_output_path", lambda _photo: faces.Path("/tmp/bbox.jpg")
    )

    record = faces._score_photo(
        photo,
        det_size=1024,
        det_thresh=0.2,
        api_key="test",
        model="model",
    )

    assert record["used_raw_fd"] is True
    assert record["flash_block_reason"] == "TIMEOUT"
    assert record["detections"] == [
        {"id": 1, "classification": 2},
        {"id": 2, "classification": 2},
    ]
    assert record["missing_faces"] == []
    assert record["M2"] == 2
    assert record["M3"] == 0
    assert record["FN2"] == 0
    assert record["FN3"] == 0
    assert record["FP0"] == 0
    assert record["score"] == 2


def test_gemini_generate_content_maps_deadline_exceeded_to_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeModels:
        def generate_content(self, **_kwargs):
            raise faces.errors.ServerError(
                504,
                {
                    "error": {
                        "code": 504,
                        "message": "Deadline expired before operation could complete.",
                        "status": "DEADLINE_EXCEEDED",
                    }
                },
                httpx.Response(
                    status_code=504,
                    request=httpx.Request("POST", "https://example.com"),
                ),
            )

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(faces.genai, "Client", FakeClient)

    with pytest.raises(faces.FlashTimeoutError):
        faces._gemini_generate_content(
            api_key="test",
            model="model",
            contents=[],
        )


def test_apply_flash_curation_uses_min_face_score() -> None:
    photo = make_photo(
        path="/tmp/apply.jpg",
        face_boxes_px=[(0, 0, 10, 10), (10, 10, 20, 20)],
    )
    score_cache = {
        faces._face_cache_key(photo.path, 1024, 0.2): {
            "signature": faces._score_signature(photo, 1024, 0.2),
            "detections": [
                {"id": 1, "classification": 1},
                {"id": 2, "classification": 3},
            ],
            "missing_faces": [
                {
                    "description": "person bottom left",
                    "classification": 2,
                    "quadrants": ["R4C1", "R4C2"],
                }
            ],
        }
    }

    applied = faces.apply_flash_curation(
        [photo],
        score_cache,
        det_size=1024,
        det_thresh=0.2,
        min_face_score=2,
    )

    assert applied == 1
    assert photo.face_boxes_px == [
        (10.0, 10.0, 20.0, 20.0),
        faces.quadrant16_box(400, 200, "R4C1"),
        faces.quadrant16_box(400, 200, "R4C2"),
    ]


def test_ensure_flash_curation_uses_unit_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_base = tmp_path / "cache"
    cache_base.mkdir()
    face_cache_path = cache_base / faces.versioned_cache_name("faces", ".json")
    score_path = faces.score_cache_path(cache_base)
    face_cache_path.write_text("{}", encoding="utf-8")
    score_path.write_text("{}\n", encoding="utf-8")

    photo = make_photo(
        path=str(tmp_path / "apply.jpg"),
        face_boxes_px=[(0, 0, 10, 10), (10, 10, 20, 20)],
    )
    curated = [
        (10.0, 10.0, 20.0, 20.0),
        faces.quadrant16_box(400, 200, "R4C1"),
        faces.quadrant16_box(400, 200, "R4C2"),
    ]
    original = list(photo.face_boxes_px)
    photo.face_boxes_px = curated
    faces._save_curated_cache(
        [photo],
        cache_base=cache_base,
        face_cache_path=face_cache_path,
        det_size=1024,
        det_thresh=0.2,
        min_face_score=2,
    )
    photo.face_boxes_px = original

    monkeypatch.setattr(
        faces,
        "apply_flash_curation",
        lambda *_args, **_kwargs: pytest.fail("should use curated cache"),
    )

    applied = faces.ensure_flash_curation(
        [photo],
        {},
        cache_base=cache_base,
        face_cache_path=face_cache_path,
        det_size=1024,
        det_thresh=0.2,
        min_face_score=2,
    )

    assert applied == 1
    assert photo.face_boxes_px == curated


def test_ensure_flash_curation_invalidates_as_a_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_base = tmp_path / "cache"
    cache_base.mkdir()
    face_cache_path = cache_base / faces.versioned_cache_name("faces", ".json")
    score_path = faces.score_cache_path(cache_base)
    face_cache_path.write_text("{}", encoding="utf-8")
    score_path.write_text("{}\n", encoding="utf-8")

    photo = make_photo(
        path=str(tmp_path / "apply.jpg"),
        face_boxes_px=[(0, 0, 10, 10), (10, 10, 20, 20)],
    )
    photo.face_boxes_px = [faces.quadrant16_box(400, 200, "R1C1")]
    faces._save_curated_cache(
        [photo],
        cache_base=cache_base,
        face_cache_path=face_cache_path,
        det_size=1024,
        det_thresh=0.2,
        min_face_score=2,
    )

    rebuilt = [(10.0, 10.0, 20.0, 20.0)]
    photo.face_boxes_px = [(0, 0, 10, 10), (10, 10, 20, 20)]
    time.sleep(0.01)
    score_path.write_text('{"changed":true}\n', encoding="utf-8")
    called: list[bool] = []

    def fake_apply(*_args, **_kwargs):
        called.append(True)
        photo.face_boxes_px = rebuilt
        return 1

    monkeypatch.setattr(faces, "apply_flash_curation", fake_apply)

    applied = faces.ensure_flash_curation(
        [photo],
        {},
        cache_base=cache_base,
        face_cache_path=face_cache_path,
        det_size=1024,
        det_thresh=0.2,
        min_face_score=2,
    )

    assert applied == 1
    assert called == [True]
    assert photo.face_boxes_px == rebuilt


def test_ensure_flash_scores_uses_snapshot_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_base = tmp_path / "cache"
    cache_base.mkdir()
    faces.face_cache_path(cache_base).write_text("{}", encoding="utf-8")

    photo = make_photo(
        path=str(tmp_path / "apply.jpg"),
        face_boxes_px=[(0, 0, 10, 10), (10, 10, 20, 20)],
    )
    key = faces._face_cache_key(photo.path, 1024, 0.2)
    record = {
        "cache_key": key,
        "signature": faces._score_signature(photo, 1024, 0.2),
        "path": str(Path(photo.path).resolve()),
        "detections": [{"id": 1, "classification": 2}],
        "missing_faces": [],
        "M2": 1,
        "M3": 0,
        "FN2": 0,
        "FN3": 0,
        "FP0": 0,
        "score": 1,
        "bbox_path": "/tmp/bbox.jpg",
        "used_raw_fd": False,
    }
    faces._save_score_snapshot(
        [photo],
        {key: record},
        cache_base=cache_base,
        det_size=1024,
        det_thresh=0.2,
    )

    monkeypatch.setattr(
        faces,
        "_load_score_cache",
        lambda _path: pytest.fail("should use score snapshot"),
    )

    loaded = faces.ensure_flash_scores(
        [photo],
        cache_base=cache_base,
        det_size=1024,
        det_thresh=0.2,
        threads=1,
    )

    assert loaded == {key: record}


def test_ensure_flash_scores_invalid_snapshot_rescores_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_base = tmp_path / "cache"
    cache_base.mkdir()
    face_cache_path = faces.face_cache_path(cache_base)
    face_cache_path.write_text("{}", encoding="utf-8")

    photo = make_photo(
        path=str(tmp_path / "apply.jpg"),
        face_boxes_px=[(0, 0, 10, 10), (10, 10, 20, 20)],
    )
    key = faces._face_cache_key(photo.path, 1024, 0.2)
    record = {
        "cache_key": key,
        "signature": faces._score_signature(photo, 1024, 0.2),
        "path": str(Path(photo.path).resolve()),
        "detections": [{"id": 1, "classification": 2}],
        "missing_faces": [],
        "M2": 1,
        "M3": 0,
        "FN2": 0,
        "FN3": 0,
        "FP0": 0,
        "score": 1,
        "bbox_path": "/tmp/bbox.jpg",
        "used_raw_fd": False,
    }
    stale_snapshot = {
        "version": 1,
        "metadata": faces._score_snapshot_metadata(
            face_cache_path=face_cache_path,
            score_path=faces.score_cache_path(cache_base),
            det_size=1024,
            det_thresh=0.2,
        ),
        "records": {key: record},
    }
    faces.score_snapshot_path(cache_base).write_text(
        json.dumps(stale_snapshot, sort_keys=True),
        encoding="utf-8",
    )
    time.sleep(0.01)
    face_cache_path.write_text('{"changed": true}', encoding="utf-8")

    monkeypatch.setattr(faces, "resolve_gemini_api_key", lambda: "test-key")
    monkeypatch.setattr(faces, "_write_bbox_overlay", lambda *_args, **_kwargs: None)

    rescored: list[str] = []

    def fake_score_photo(*args, **_kwargs):
        photo_arg = args[0]
        rescored.append(photo_arg.path)
        rescored_record = dict(record)
        rescored_record["bbox_bytes_b64"] = ""
        rescored_record["bbox_path"] = str(tmp_path / "bbox.jpg")
        return rescored_record

    monkeypatch.setattr(faces, "_score_photo", fake_score_photo)

    loaded = faces.ensure_flash_scores(
        [photo],
        cache_base=cache_base,
        det_size=1024,
        det_thresh=0.2,
        threads=1,
    )

    snapshot = json.loads(
        faces.score_snapshot_path(cache_base).read_text(encoding="utf-8")
    )
    expected_record = dict(record)
    expected_record["bbox_path"] = str(tmp_path / "bbox.jpg")

    assert rescored == [photo.path]
    assert loaded == {key: expected_record}
    assert snapshot["records"] == {key: expected_record}


def test_save_cache_skips_rewriting_unchanged_json(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    data = {"version": 1, "records": {"a": {"b": 1}}}

    collage.save_cache(cache_path, data)
    first_mtime = cache_path.stat().st_mtime_ns
    time.sleep(0.01)
    collage.save_cache(cache_path, data)
    second_mtime = cache_path.stat().st_mtime_ns

    assert second_mtime == first_mtime


def test_normalize_face_boxes_discards_tiny_slivers() -> None:
    boxes = faces._normalize_face_boxes(
        [
            (-5.0, 10.0, 0.02, 50.0),
            (10.0, 20.0, 80.0, 20.2),
            (15.0, 25.0, 90.0, 120.0),
        ],
        w_px=400,
        h_px=200,
    )

    assert boxes == [(15.0, 25.0, 90.0, 120.0)]


def test_detect_faces_uses_cached_boxes_as_is(tmp_path: Path) -> None:
    image_path = tmp_path / "cached.jpg"
    image_path.write_bytes(b"jpeg")
    photo = make_photo(path=str(image_path))
    det_size = 1024
    det_thresh = 0.2
    key = faces._face_cache_key(photo.path, det_size, det_thresh)
    records = {
        key: {
            "w": 400,
            "h": 200,
            "faces": [
                [0.0, 10.0, 0.023345947265625, 50.0],
                [15.0, 25.0, 90.0, 120.0],
            ],
        }
    }

    faces.detect_faces(
        [photo],
        records,
        cache_mtime=float("inf"),
        gpus=None,
        det_size=det_size,
        det_thresh=det_thresh,
    )

    assert photo.face_boxes_px == [
        (0.0, 10.0, 0.023345947265625, 50.0),
        (15.0, 25.0, 90.0, 120.0),
    ]
    assert records[key]["faces"] == [
        [0.0, 10.0, 0.023345947265625, 50.0],
        [15.0, 25.0, 90.0, 120.0],
    ]


def test_detect_faces_uses_threaded_cache_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = tmp_path / "cached-threaded.jpg"
    image_path.write_bytes(b"jpeg")
    photo = make_photo(path=str(image_path))
    det_size = 1024
    det_thresh = 0.2
    key = faces._face_cache_key(photo.path, det_size, det_thresh)
    records = {
        key: {
            "w": 400,
            "h": 200,
            "faces": [[1.0, 2.0, 3.0, 4.0]],
        }
    }
    used_workers: dict[str, int] = {}

    class FakeThreadPoolExecutor:
        def __init__(self, *, max_workers: int):
            used_workers["count"] = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, fn, iterable):
            return [fn(item) for item in iterable]

    monkeypatch.setattr(faces, "ThreadPoolExecutor", FakeThreadPoolExecutor)

    faces.detect_faces(
        [photo],
        records,
        cache_mtime=float("inf"),
        gpus=None,
        det_size=det_size,
        det_thresh=det_thresh,
    )

    assert used_workers["count"] == 1
    assert photo.face_boxes_px == [(1.0, 2.0, 3.0, 4.0)]


def test_call_gemini_flash_runs_localization_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = make_photo(face_boxes_px=[(0, 0, 10, 10)])

    class FakeResponse:
        prompt_feedback = None
        candidates = []

        def __init__(self, text: str):
            self.text = text

    monkeypatch.setattr(
        faces,
        "_build_overlay_bytes",
        lambda _photo, **kwargs: b"score" if kwargs["include_boxes"] else b"quadrants",
    )
    responses = iter(
        [
            FakeResponse(
                '{"detections":[{"id":1,"classification":2}],"missing_faces":[["kid on right",2],["tiny face in crowd",1]]}'
            ),
            FakeResponse(
                '{"localized_missing_faces":[{"description":"kid on right","quadrants":["R2C3","R2C4"]}]}'
            ),
        ]
    )
    monkeypatch.setattr(
        faces,
        "_gemini_generate_content",
        lambda **_kwargs: next(responses),
    )

    detections, missing, image_bytes = faces._call_gemini_flash(
        api_key="test",
        model="model",
        photo=photo,
        detections=photo.face_boxes_px,
    )

    assert detections == {1: 2}
    assert missing == [
        {"description": "kid on right", "classification": 2, "quadrant": ""},
        {"description": "tiny face in crowd", "classification": 1, "quadrant": ""},
    ]
    assert image_bytes == b"score"

    localized = faces._localize_missing_faces(
        api_key="test",
        model="model",
        photo=photo,
        missing_faces=missing,
    )

    assert localized == [
        {
            "description": "kid on right",
            "classification": 2,
            "quadrant": "",
            "quadrants": ["R2C3", "R2C4"],
        },
        {"description": "tiny face in crowd", "classification": 1, "quadrant": ""},
    ]


def test_score_from_classes_ignores_unlocalized_missing_faces() -> None:
    m2, m3, fn2, fn3, fp0, score = faces._score_from_classes(
        {1: 2, 2: 3},
        [
            {
                "description": "localized secondary",
                "classification": 2,
                "quadrants": ["R1C2", "R2C2"],
            },
            {"description": "never mind", "classification": 3, "quadrant": ""},
        ],
    )

    assert (m2, m3, fn2, fn3, fp0, score) == (1, 1, 1, 0, 0, 1)
