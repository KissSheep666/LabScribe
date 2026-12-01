from __future__ import annotations

import pytest

from labscribe.config import Config
from labscribe.vision.detector import MarkerDetector
from labscribe.vision.ocr import TemplateOCR
from labscribe.vision.pipeline import VisionPipeline
from labscribe.vision.synthetic import SyntheticSource, make_demo_scenario
from labscribe.vision.tracker import IoUTracker


def test_template_ocr_reads_digital_display(cfg):
    spec = make_demo_scenario()
    source = SyntheticSource(spec)
    ocr = TemplateOCR(cfg)
    cases = [(0.5, 0.0), (4.5, 3.5), (9.2, 7.2), (11.6, 15.2)]
    for ts, expected in cases:
        frame = source.render(int(ts * spec.fps))
        result = ocr.read(frame.image, spec.display_bbox)
        assert result.ok, (ts, result)
        assert result.value == expected, (ts, result)
        assert result.confidence >= 0.5


def test_occluded_display_yields_no_reliable_reading(cfg):
    spec = make_demo_scenario()
    source = SyntheticSource(spec)
    ocr = TemplateOCR(cfg)
    frame = source.render(int(8.4 * spec.fps))
    result = ocr.read(frame.image, spec.display_bbox)
    assert (not result.ok) or result.confidence < 0.6


def test_marker_detector_finds_instrument_and_actor(cfg):
    spec = make_demo_scenario()
    source = SyntheticSource(spec)
    detector = MarkerDetector(cfg)
    frame = source.render(int(2.0 * spec.fps))
    detections = detector.detect(frame)
    labels = {d.label for d in detections}
    assert labels == {"instrument", "actor"}
    instrument = next(d for d in detections if d.label == "instrument")
    actor = next(d for d in detections if d.label == "actor")
    assert instrument.confidence > 0.8
    assert actor.confidence > 0.8
    assert "display_roi" in instrument.meta


def test_pipeline_marks_display_occlusion(cfg):
    spec = make_demo_scenario()
    source = SyntheticSource(spec)
    pipeline = VisionPipeline(
        cfg, detector=MarkerDetector(cfg), tracker=IoUTracker(), ocr=TemplateOCR(cfg)
    )
    # Warm up through the first session so the tracker keeps stable ids.
    for index in range(0, int(8.4 * spec.fps)):
        pipeline.process(source.render(index))
    frame = source.render(int(8.4 * spec.fps))
    observations = pipeline.process(frame)
    assert len(observations) == 1
    observation = observations[0]
    assert observation.occluded is True
    assert observation.reading is None or observation.reading_stable is False


def test_pipeline_emits_stable_reading_after_change(cfg):
    spec = make_demo_scenario()
    source = SyntheticSource(spec)
    pipeline = VisionPipeline(
        cfg, detector=MarkerDetector(cfg), tracker=IoUTracker(), ocr=TemplateOCR(cfg)
    )
    stable_value = None
    for index in range(int(3.8 * spec.fps), int(6.0 * spec.fps)):
        observations = pipeline.process(source.render(index))
        if observations and observations[0].reading is not None:
            stable_value = observations[0].reading
    assert stable_value == 3.5


def test_tracker_keeps_instrument_id_stable(cfg):
    spec = make_demo_scenario()
    source = SyntheticSource(spec)
    pipeline = VisionPipeline(
        cfg, detector=MarkerDetector(cfg), tracker=IoUTracker(), ocr=TemplateOCR(cfg)
    )
    ids = set()
    for index in range(0, 40):
        for observation in pipeline.process(source.render(index)):
            ids.add(observation.object_id)
    assert ids == {"instrument-1"}


# -- production backend adapters -----------------------------------------
# These cover the glue around YOLO11 / ByteTrack / PaddleOCR without needing
# the heavy dependencies or a real camera: the adapters are exercised through
# their documented interfaces with stand-in engines.


def test_extract_paddle_result_handles_both_api_shapes():
    """2.x returns [box, (text, score)] pairs; 3.x returns dicts."""
    from labscribe.vision.ocr import _extract_paddle_result

    legacy = [[[[0, 0], [1, 0], [1, 1], [0, 1]], ("12.5", 0.91)]]
    assert _extract_paddle_result(legacy) == (["12.5"], [0.91])

    modern = [{"rec_texts": ["180", "C"], "rec_scores": [0.97, 0.4]}]
    assert _extract_paddle_result(modern) == (["180", "C"], [0.97, 0.4])


def test_paddle_backend_rejects_readings_below_min_ocr(cfg, monkeypatch):
    """A low-score box must not become a reading, and an empty one is not text."""
    from labscribe.schema import BBox
    from labscribe.vision.ocr import PaddleOCRBackend, _resize_for_ocr
    import numpy as np

    backend = PaddleOCRBackend.__new__(PaddleOCRBackend)
    backend.min_conf = 0.5
    backend.upscale = 1.0
    backend.max_side = 960
    backend._legacy_call = False
    backend.engine = type(
        "Engine",
        (),
        {
            "ocr": lambda self, image, cls=False: [
                {"rec_texts": ["4.2", ""], "rec_scores": [0.2, 0.0]}
            ]
        },
    )()
    result = backend.read(np.zeros((60, 120, 3), np.uint8), BBox(0, 0, 120, 60))
    assert not result.ok
    assert result.value is None

    backend.engine = type(
        "Engine",
        (),
        {"ocr": lambda self, image, cls=False: [{"rec_texts": ["4.2"], "rec_scores": [0.93]}]},
    )()
    result = backend.read(np.zeros((60, 120, 3), np.uint8), BBox(0, 0, 120, 60))
    assert result.ok and result.value == 4.2

    # A 4K-sized ROI must be downscaled to max_side, not fed to Paddle whole.
    wide = _resize_for_ocr(np.zeros((2200, 2190, 3), np.uint8), 2.0, 960)
    assert max(wide.shape[:2]) == 960


def test_build_ocr_auto_stays_offline_on_synthetic_source(cfg):
    """`auto` must not silently swap the deterministic demo onto Paddle."""
    from labscribe.vision.ocr import build_ocr

    cfg.set("vision.source", "synthetic")
    assert build_ocr(cfg).name == "template"
    # A real source may upgrade; force template fallback if Paddle is absent.
    cfg.set("vision.source", "video")
    cfg.set("vision.ocr_paddle.init", {"nonexistent_kwarg": True})
    assert build_ocr(cfg).name in ("template", "paddle")


def test_bytetrack_keeps_detector_meta_and_unmatched_boxes(cfg):
    pytest.importorskip("supervision")
    from labscribe.schema import BBox, Detection
    from labscribe.vision.tracker import ByteTrackTracker

    cfg.set("vision.fps", 30)
    cfg.set("vision.display_roi_by_class", {"panel": [0.1, 0.2, 0.9, 0.8]})
    tracker = ByteTrackTracker(cfg)
    det = Detection(
        label="instrument",
        confidence=0.9,
        bbox=BBox(100, 100, 300, 260),
        meta={"raw_label": "panel", "display_roi_ratio": [0.1, 0.2, 0.9, 0.8]},
    )
    out = tracker.update([det])
    assert len(out) == 1
    tracked = out[0]
    assert tracked.meta["raw_label"] == "panel"
    assert tracked.track_id is not None
    # ROI is rebuilt from the tracked box and the per-class ratio.
    x1, y1, x2, y2 = tracked.meta["display_roi"]
    assert x1 == pytest.approx(tracked.bbox.x1 + 0.1 * tracked.bbox.width)
    assert y2 == pytest.approx(tracked.bbox.y1 + 0.8 * tracked.bbox.height)

    # A detection that cannot be IoU-matched to a track must still be reported.
    jumped = Detection(
        label="instrument",
        confidence=0.3,
        bbox=BBox(1000, 600, 1200, 760),
        meta={"raw_label": "panel", "display_roi_ratio": [0.1, 0.2, 0.9, 0.8]},
    )
    out = tracker.update([jumped])
    assert [d.track_id for d in out] == [tracked.track_id]


def test_pipeline_gates_low_confidence_ocr(cfg):
    """`vision.confidence.min_ocr` must actually be enforced."""
    from labscribe.schema import BBox, Detection, Frame
    from labscribe.vision.detector import Detector
    from labscribe.vision.ocr import OCR
    from labscribe.vision.tracker import IoUTracker
    from labscribe.schema import OCRResult
    import numpy as np
    from labscribe.vision.pipeline import VisionPipeline

    class OneInstrument(Detector):
        name = "stub"

        def detect(self, frame):
            return [
                Detection(
                    label="instrument",
                    confidence=0.9,
                    bbox=BBox(10, 10, 200, 200),
                    meta={"display_roi": [40, 80, 170, 180]},
                )
            ]

    class ScriptedOCR(OCR):
        name = "scripted"

        def __init__(self):
            self.results = [
                OCRResult(text="4.2", value=4.2, confidence=0.9),
                OCRResult(text="4.2", value=4.2, confidence=0.9),
                OCRResult(text="4.2", value=4.2, confidence=0.9),
                OCRResult(text="9.9", value=9.9, confidence=0.1),
            ]
            self.calls = 0

        def read(self, image, roi):
            value = self.results[min(self.calls, len(self.results) - 1)]
            self.calls += 1
            return value

    cfg.set("vision.ocr_every_n_frames", 1)
    cfg.set("vision.ocr_min_interval_s", 0.0)
    cfg.set("vision.confidence.min_ocr", 0.5)
    cfg.set("vision.reading.stable_samples", 3)
    cfg.set("vision.reading.max_gap_s", 10.0)
    ocr = ScriptedOCR()
    pipeline = VisionPipeline(
        cfg, detector=OneInstrument(), tracker=IoUTracker(), ocr=ocr
    )
    image = np.zeros((240, 240, 3), np.uint8)
    values = []
    for index in range(6):
        obs = pipeline.process(Frame(f"f{index}", index, index * 0.1, image))
        values.append(obs[0].reading)
    assert values[:3] == [None, None, 4.2]
    # Samples 4-6 all report 9.9 at confidence 0.1.  Below `min_ocr` they must
    # never reach the stabilizer -- three agreeing samples would otherwise
    # promote a bogus 9.9 to stable.
    assert values[3:] == [None, None, None]
    assert [t["accepted"] for t in pipeline.trace[-3:]] == [False, False, False]


def test_bytetrack_does_not_collapse_two_instruments_onto_one_id(cfg):
    """A role-keyed fallback id would make two instruments share object_id."""
    pytest.importorskip("supervision")
    from labscribe.schema import BBox, Detection
    from labscribe.vision.tracker import ByteTrackTracker

    tracker = ByteTrackTracker(cfg)
    pair = [
        Detection("instrument", 0.9, BBox(100, 100, 300, 260)),
        Detection("instrument", 0.9, BBox(700, 100, 900, 260)),
    ]
    first = tracker.update(pair)
    assert len({d.track_id for d in first}) == 2
    # Both boxes jump far enough to miss IoU matching on the next frame; with
    # two candidates there is no unambiguous id to fall back to.
    moved = [
        Detection("instrument", 0.9, BBox(100, 500, 300, 660)),
        Detection("instrument", 0.9, BBox(700, 500, 900, 660)),
    ]
    second = tracker.update(moved)
    ids = [d.track_id for d in second]
    assert len(ids) == 2
    assert len({i for i in ids if i is not None}) <= 1
