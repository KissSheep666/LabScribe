from __future__ import annotations

import cv2
import numpy as np
import pytest

from labscribe.config import Config
from labscribe.schema import BBox
from labscribe.vision.ocr import GlmOCRBackend, _glm_numeric_candidates


def _cfg(**overrides) -> Config:
    cfg = Config.load(None)
    cfg.set("vision.ocr", "glm")
    cfg.set("vision.ocr_glm.api_key", "test-key")
    for dotted, value in overrides.items():
        cfg.set(dotted.replace("__", "."), value)
    return cfg


def _display(fill: int = 30) -> np.ndarray:
    img = np.full((120, 240, 3), fill, np.uint8)
    return img


def test_glm_backend_requires_api_key():
    cfg = Config.load(None)
    cfg.set("vision.ocr", "glm")
    cfg.set("vision.ocr_glm.api_key", None)
    with pytest.raises(RuntimeError):
        GlmOCRBackend(cfg)


def test_glm_reads_value_from_layout_blocks(monkeypatch):
    ocr = GlmOCRBackend(_cfg())
    payload = {
        "md_results": "## 7.2",
        "layout_details": [
            [
                {"label": "text", "bbox_2d": [0.3, 0.4, 0.7, 0.8], "content": "## 7.2"},
                {"label": "text", "bbox_2d": [0.1, 0.1, 0.2, 0.2], "content": "TITRATOR"},
            ]
        ],
    }

    class _Resp:
        status_code = 200

        def json(self):
            return payload

    calls = []

    def fake_post(url, headers=None, json=None):
        calls.append(json)
        return _Resp()

    monkeypatch.setattr(ocr._client, "post", fake_post)
    result = ocr.read(_display(), BBox(10, 10, 200, 100))
    assert result.ok
    assert result.value == pytest.approx(7.2)
    assert result.confidence > 0.5
    # The crop is sent as a data URI, not a bare base64 blob (the API 400s on
    # bare base64).
    assert calls[0]["file"].startswith("data:image/png;base64,")
    ocr.close()


def test_glm_failed_response_returns_not_ok(monkeypatch):
    ocr = GlmOCRBackend(_cfg())

    class _Resp:
        status_code = 500

        def json(self):
            return {}

    monkeypatch.setattr(ocr._client, "post", lambda *a, **k: _Resp())
    result = ocr.read(_display(), BBox(10, 10, 200, 100))
    assert not result.ok
    assert result.value is None
    ocr.close()


def test_glm_network_error_degrades_to_not_ok(monkeypatch):
    ocr = GlmOCRBackend(_cfg())

    def boom(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(ocr._client, "post", boom)
    result = ocr.read(_display(), BBox(10, 10, 200, 100))
    assert not result.ok
    assert result.value is None
    ocr.close()


def test_glm_caches_unchanged_display(monkeypatch):
    ocr = GlmOCRBackend(_cfg())
    payload = {
        "layout_details": [
            [{"label": "text", "bbox_2d": [0, 0, 1, 1], "content": "3.5"}]
        ]
    }

    class _Resp:
        status_code = 200

        def json(self):
            return payload

    monkeypatch.setattr(ocr._client, "post", lambda *a, **k: _Resp())
    frame = _display()
    roi = BBox(10, 10, 200, 100)
    first = ocr.read(frame, roi)
    second = ocr.read(frame, roi)
    assert first.ok and second.ok
    assert ocr.calls == 1
    # A visibly different display must not reuse the cache.
    frame2 = _display(fill=200)
    cv2.rectangle(frame2, (40, 30), (200, 90), (255, 255, 255), -1)
    ocr.read(frame2, roi)
    assert ocr.calls == 2
    ocr.close()


def test_glm_respects_min_interval(monkeypatch):
    ocr = GlmOCRBackend(_cfg(vision__ocr_glm__min_interval_s=60.0,
                              vision__ocr_glm__skip_change_threshold=0.0))
    payload = {
        "layout_details": [
            [{"label": "text", "bbox_2d": [0, 0, 1, 1], "content": "1.0"}]
        ]
    }

    class _Resp:
        status_code = 200

        def json(self):
            return payload

    monkeypatch.setattr(ocr._client, "post", lambda *a, **k: _Resp())
    roi = BBox(10, 10, 200, 100)
    ocr.read(_display(30), roi)
    ocr.read(_display(220), roi)
    assert ocr.calls == 1
    ocr.close()


def test_glm_prefers_the_largest_clean_number():
    payload = {
        "layout_details": [
            [
                {"label": "text", "bbox_2d": [0.0, 0.0, 0.3, 0.1], "content": "TITRATOR"},
                {"label": "text", "bbox_2d": [0.2, 0.3, 0.8, 0.9], "content": "15.2"},
                {"label": "text", "bbox_2d": [0.0, 0.9, 0.2, 1.0], "content": "v1.2"},
            ]
        ]
    }
    candidates = _glm_numeric_candidates(payload)
    assert candidates
    assert candidates[0][0] == pytest.approx(15.2)


def test_glm_falls_back_to_markdown_when_layout_missing():
    payload = {"md_results": "## 7.2"}
    candidates = _glm_numeric_candidates(payload)
    assert candidates and candidates[0][0] == pytest.approx(7.2)


def test_glm_returns_nothing_for_text_without_numbers():
    payload = {"md_results": "TITRATOR"}
    assert _glm_numeric_candidates(payload) == []


def test_glm_change_metric_ignores_background_and_counts_strokes():
    """The cache-invalidation score must be about display strokes, not noise."""
    ocr = GlmOCRBackend(_cfg())
    base = np.full((120, 240, 3), 20, np.uint8)
    # Same background, the lit digit area redrawn: this is a real change.
    changed = base.copy()
    cv2.rectangle(changed, (40, 30), (200, 95), (240, 240, 240), -1)
    cv2.rectangle(changed, (90, 50), (150, 80), (20, 20, 20), -1)
    a = ocr._display_sample(base)
    b = ocr._display_sample(changed)
    assert ocr._change(a, b) >= ocr.skip_threshold
    # Identical crops score zero.
    assert ocr._change(a, ocr._display_sample(base.copy())) == 0.0
    # A uniform brightness shift on a featureless crop is not a reading change.
    flat_a = ocr._display_sample(np.full((120, 240, 3), 5, np.uint8))
    flat_b = ocr._display_sample(np.full((120, 240, 3), 9, np.uint8))
    assert ocr._change(flat_a, flat_b) == 0.0
    ocr.close()


def test_glm_cache_expires_so_a_stale_reading_cannot_live_forever(monkeypatch):
    ocr = GlmOCRBackend(_cfg(vision__ocr_glm__max_cache_age_s=0.05,
                              vision__ocr_glm__skip_change_threshold=1e9))
    payload = {
        "layout_details": [[{"label": "text", "bbox_2d": [0, 0, 1, 1], "content": "4.2"}]]
    }

    class _Resp:
        status_code = 200

        def json(self):
            return payload

    monkeypatch.setattr(ocr._client, "post", lambda *a, **k: _Resp())
    frame = _display()
    roi = BBox(10, 10, 200, 100)
    ocr.read(frame, roi)
    ocr.read(frame, roi)          # identical pixels, inside the age limit
    assert ocr.calls == 1
    import time as _time

    _time.sleep(0.08)             # past max_cache_age_s -> must re-read
    ocr.read(frame, roi)
    assert ocr.calls == 2
    ocr.close()
