from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from ..config import Config
from ..schema import BBox, Detection

log = logging.getLogger(__name__)


class Tracker(ABC):
    name = "base"

    @abstractmethod
    def update(self, detections: list[Detection]) -> list[Detection]:
        raise NotImplementedError


class IoUTracker(Tracker):
    """Small greedy IoU tracker used when ByteTrack is unavailable."""

    name = "iou"

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 12):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._tracks: dict[str, dict] = {}
        self._counter = 0

    def update(self, detections: list[Detection]) -> list[Detection]:
        for track in self._tracks.values():
            track["age"] += 1
        assigned: set[str] = set()
        for det in detections:
            best_id = None
            best_iou = self.iou_threshold
            for track_id, track in self._tracks.items():
                if track_id in assigned or track["label"] != det.label:
                    continue
                iou = det.bbox.iou(track["bbox"])
                if iou >= best_iou:
                    best_iou = iou
                    best_id = track_id
            if best_id is None:
                self._counter += 1
                best_id = f"{det.label}-{self._counter}"
                self._tracks[best_id] = {
                    "label": det.label,
                    "bbox": det.bbox,
                    "age": 0,
                }
            else:
                self._tracks[best_id]["bbox"] = det.bbox
                self._tracks[best_id]["age"] = 0
            det.track_id = best_id
            assigned.add(best_id)
        for track_id in [tid for tid, track in self._tracks.items() if track["age"] > self.max_age]:
            del self._tracks[track_id]
        return detections


class ByteTrackTracker(Tracker):
    """Adapter around ``supervision.ByteTrack`` (same algorithm as ByteTrack)."""

    name = "bytetrack"

    def __init__(self, cfg: Config):
        import supervision as sv  # lazy heavy import

        self.sv = sv
        self.display_ratio = list(cfg.get("vision.display_roi", [0.20, 0.52, 0.80, 0.86]))
        # ``supervision`` only *activates* a new track above this score.  Left
        # at its 0.25 default it silently drops everything the detector was
        # configured to keep below that, so low-confidence deployments (a COCO
        # proxy class scoring 0.2) would lose the instrument entirely.
        min_detection = float(cfg.get("vision.confidence.min_detection", 0.45))
        activation = cfg.get("vision.bytetrack.activation_threshold")
        if activation is None:
            activation = min(0.25, min_detection)
        self.tracker = sv.ByteTrack(
            track_activation_threshold=float(activation),
            lost_track_buffer=int(cfg.get("vision.bytetrack.lost_track_buffer", 30)),
            minimum_matching_threshold=float(
                cfg.get("vision.bytetrack.minimum_matching_threshold", 0.8)
            ),
            frame_rate=int(cfg.get("vision.fps", 30) or 30),
        )
        # External ids seen last frame, per role.  Only reused when the role
        # had exactly one track -- with two instruments a single role-keyed id
        # would make both collapse onto one object_id in the state machine.
        self._last_ids: dict[str, list[str]] = {}

    def update(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            self.tracker.update_with_detections(self.sv.Detections.empty())
            return []
        import numpy as np

        roles = sorted({d.label for d in detections})
        role_to_id = {role: i for i, role in enumerate(roles)}
        sv_dets = self.sv.Detections(
            xyxy=np.array([d.bbox.as_list() for d in detections], dtype=np.float32),
            confidence=np.array([d.confidence for d in detections], dtype=np.float32),
            class_id=np.array([role_to_id[d.label] for d in detections], dtype=int),
            # ``data`` survives Detections.__getitem__, so detector metadata
            # (raw_label, per-class display_roi) can be matched back to tracks.
            data={"source_index": np.arange(len(detections))},
        )
        tracked = self.tracker.update_with_detections(sv_dets)
        out: list[Detection] = []
        source_index = tracked.data.get("source_index") if tracked.data is not None else None
        matched: set[int] = set()
        seen: dict[str, list[str]] = {}
        # Snapshot before the pass: a frame where the tracker returns nothing
        # must not erase the ids the fallback below relies on.
        previous_ids = {role: list(ids) for role, ids in self._last_ids.items()}
        for i in range(len(tracked) if tracked is not None else 0):
            xyxy = tracked.xyxy[i].tolist()
            role = roles[int(tracked.class_id[i])] if tracked.class_id is not None else "instrument"
            track_id = tracked.tracker_id[i] if tracked.tracker_id is not None else None
            source = None
            if source_index is not None and i < len(source_index):
                source_idx = int(source_index[i])
                matched.add(source_idx)
                if 0 <= source_idx < len(detections):
                    source = detections[source_idx]
            if track_id is not None:
                seen.setdefault(role, []).append(f"{role}-{track_id}")
            bbox = BBox(*xyxy)
            out.append(
                Detection(
                    label=role,
                    confidence=float(tracked.confidence[i]),
                    bbox=bbox,
                    track_id=f"{role}-{track_id}" if track_id is not None else None,
                    meta=self._meta_for(source, role, bbox),
                )
            )
        # ``supervision`` re-matches tracks to detections by IoU (>0.5) at the
        # end and silently drops the rest, so a fast-moving or briefly-rejected
        # box vanishes for that frame even though the detector found it.  The
        # pipeline already filtered by ``min_detection``, so keep those boxes
        # and give them the last known track id to avoid object_id churn.
        for idx, det in enumerate(detections):
            if idx in matched:
                continue
            previous = seen.get(det.label) or previous_ids.get(det.label) or []
            out.append(
                Detection(
                    label=det.label,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    track_id=previous[0] if len(previous) == 1 else None,
                    meta=self._meta_for(det, det.label, det.bbox),
                )
            )
        # Keep ids from roles the tracker did not report this frame.
        merged = dict(previous_ids)
        merged.update(seen)
        self._last_ids = merged
        return out

    def _meta_for(self, source: Detection | None, role: str, bbox: BBox) -> dict:
        """Carry detector meta through, recomputing the display ROI for ``bbox``.

        The absolute ``display_roi`` from the detector belongs to the detected
        box, not to the tracker's smoothed box, so it is rebuilt here from the
        relative ratio.  That is also what makes ``display_roi_by_class`` work
        on the tracking path.
        """
        meta = {k: v for k, v in (source.meta if source else {}).items() if k != "display_roi"}
        if role != "instrument":
            return meta
        ratio = (source.meta.get("display_roi_ratio") if source else None) or self.display_ratio
        rx1, ry1, rx2, ry2 = (float(v) for v in ratio)
        meta["display_roi"] = [
            bbox.x1 + rx1 * bbox.width,
            bbox.y1 + ry1 * bbox.height,
            bbox.x1 + rx2 * bbox.width,
            bbox.y1 + ry2 * bbox.height,
        ]
        meta["display_roi_ratio"] = [rx1, ry1, rx2, ry2]
        return meta


def build_tracker(cfg: Config) -> Tracker:
    mode = str(cfg.get("vision.tracker", "auto")).lower()
    if mode == "iou":
        return IoUTracker()
    if mode in ("bytetrack", "auto"):
        try:
            tracker = ByteTrackTracker(cfg)
            if mode == "auto":
                log.warning("vision.tracker=auto: using ByteTrack backend")
            return tracker
        except Exception as exc:  # noqa: BLE001
            if mode == "bytetrack":
                raise
            log.warning("ByteTrack unavailable (%s); falling back to IoU tracker", exc)
    return IoUTracker()
