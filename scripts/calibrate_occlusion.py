"""Measure OCR accuracy vs. display occlusion ratio.

Overlays a rectangle covering X% of the display ROI (growing from the right
edge, like a hand entering the frame) and checks whether the OCR still reads
the ground-truth value. Produces the curve used to pick
`vision.display_occlusion_ratio`.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from labscribe.config import Config
from labscribe.vision.ocr import TemplateOCR
from labscribe.vision.synthetic import SyntheticSource, make_demo_scenario
from labscribe.vision.utils import bbox_to_int

RATIOS = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
FRAMES_PER_RATIO = 100
OUT = Path("data/tmp/occlusion_calibration.json")


def occlude(image: np.ndarray, roi: tuple[int, int, int, int], ratio: float) -> np.ndarray:
    """Cover `ratio` of the ROI area with a skin-coloured bar from the right."""
    if ratio <= 0:
        return image
    x1, y1, x2, y2 = roi
    h = y2 - y1
    w = x2 - x1
    cover_w = int(round(w * ratio))
    if cover_w <= 0:
        return image
    out = image.copy()
    cv2.rectangle(out, (x2 - cover_w, y1), (x2 - 1, y2 - 1), (70, 175, 250), -1)
    return out


def main() -> None:
    cfg = Config.load()
    ocr = TemplateOCR(cfg)
    spec = make_demo_scenario(fps=int(cfg.get("vision.fps", 10)))
    source = SyntheticSource(spec)
    roi = bbox_to_int(spec.display_bbox, spec.width, spec.height)

    # Sample frames spread across the whole scenario, skipping the frames where
    # the synthetic scene already blanks the display.
    blanks = set(spec.ocr_dropouts)
    candidates = [
        i for i in range(spec.frame_count)
        if i not in blanks and not spec.occluded_at(i / spec.fps)
    ]
    step = max(1, len(candidates) // FRAMES_PER_RATIO)
    indices = candidates[::step][:FRAMES_PER_RATIO]

    results = []
    for ratio in RATIOS:
        correct = 0
        attempted = 0
        wrong_values: dict[str, int] = {}
        for idx in indices:
            frame = source.render(idx)
            truth = spec.reading_at(frame.ts)
            image = occlude(frame.image, roi, ratio)
            result = ocr.read(image, spec.display_bbox)
            attempted += 1
            if result.ok and result.value is not None:
                if abs(result.value - truth) < 1e-6:
                    correct += 1
                else:
                    key = f"{result.text} (truth {truth})"
                    wrong_values[key] = wrong_values.get(key, 0) + 1
        results.append(
            {
                "ratio": ratio,
                "frames": attempted,
                "correct": correct,
                "accuracy_pct": round(100.0 * correct / attempted, 1) if attempted else 0.0,
                "misreads": dict(sorted(wrong_values.items(), key=lambda kv: -kv[1])[:5]),
            }
        )
        print(f"  {ratio*100:>4.0f}%  correct {correct:>3}/{attempted:<3}  "
              f"acc {results[-1]['accuracy_pct']:>5.1f}%")

    if spec.occluded_at(0) or spec.occluded_at(8.4):
        pass
    payload = {
        "scenario": spec.scenario_id,
        "scenario_seed": spec.seed,
        "ocr": "template",
        "display_roi": list(roi),
        "frames_per_ratio": FRAMES_PER_RATIO,
        "occluder": "skin-coloured bar from the right edge",
        "results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
