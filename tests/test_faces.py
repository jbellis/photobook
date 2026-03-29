import datetime as dt

import pytest

from photobook import faces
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
        missing_faces=[["Q1", 1], ["Q2", 2], ["Q3", 3]],
        min_face_score=2,
    )

    assert curated == [
        (10.0, 10.0, 20.0, 20.0),
        (20.0, 20.0, 30.0, 30.0),
        faces.quadrant_box(400, 200, "Q2"),
        faces.quadrant_box(400, 200, "Q3"),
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
    monkeypatch.setattr(faces, "_build_overlay_bytes", lambda _photo: b"overlay")
    monkeypatch.setattr(faces, "_bbox_output_path", lambda _photo: faces.Path("/tmp/bbox.jpg"))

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
    monkeypatch.setattr(faces, "_build_overlay_bytes", lambda _photo: b"overlay")
    monkeypatch.setattr(faces, "_bbox_output_path", lambda _photo: faces.Path("/tmp/bbox.jpg"))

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
            "missing_faces": [["Q4", 2]],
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
        faces.quadrant_box(400, 200, "Q4"),
    ]


def test_call_gemini_flash_retries_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    photo = make_photo(face_boxes_px=[(0, 0, 10, 10)])
    class FakeResponse:
        prompt_feedback = None
        candidates = []
        text = '{"detections":[{"id":1,"classification":2}],"missing_faces":[]}'

    monkeypatch.setattr(faces, "_build_overlay_bytes", lambda _photo: b"overlay")
    monkeypatch.setattr(faces, "_gemini_generate_content", lambda **_kwargs: FakeResponse())

    detections, missing, image_bytes = faces._call_gemini_flash(
        api_key="test",
        model="model",
        photo=photo,
        detections=photo.face_boxes_px,
    )

    assert detections == {1: 2}
    assert missing == []
    assert image_bytes == b"overlay"
