from __future__ import annotations

import base64
import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..config import Config
from ..schema import BBox, OCRResult
from .fonts import get_font
from .utils import bbox_to_int

log = logging.getLogger(__name__)

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


class OCR(ABC):
    name = "base"

    @abstractmethod
    def read(self, image: np.ndarray, roi: BBox) -> OCRResult:
        raise NotImplementedError

    def close(self) -> None:
        return None


class TemplateOCR(OCR):
    """Offline digit OCR: segment glyphs, match normalized 0-9 templates.

    Designed for bright digits on a dark digital display.  It is deliberately
    deterministic and dependency-free so the demo and the evaluation harness
    produce reproducible numbers; production uses :class:`PaddleOCRBackend`.
    """

    name = "template"

    def __init__(self, cfg: Config):
        self.min_conf = float(cfg.get("vision.confidence.min_ocr", 0.5))
        self._templates: dict[str, np.ndarray] | None = None

    def _ensure_templates(self) -> dict[str, np.ndarray]:
        if self._templates is not None:
            return self._templates
        templates: dict[str, np.ndarray] = {}
        for digit in "0123456789":
            canvas = Image.new("L", (120, 160), 0)
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 8), digit, font=get_font(120), fill=255)
            arr = np.array(canvas)
            ys, xs = np.where(arr > 80)
            if len(ys) == 0:
                continue
            glyph = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            glyph = cv2.resize(glyph, (24, 32), interpolation=cv2.INTER_AREA)
            templates[digit] = (glyph > 110).astype(np.uint8)
        self._templates = templates
        return templates

    def read(self, image: np.ndarray, roi: BBox) -> OCRResult:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox_to_int(roi, w, h)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 6:
            return OCRResult.failed("empty display roi")

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        scale = 120.0 / max(1, gray.shape[0])
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.resize(hsv, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

        # Bright, unsaturated pixels = display digits.  Orange skin/gloves are
        # saturated and therefore excluded even if they occlude the display.
        mask = ((gray > 145) & (hsv[:, :, 1] < 125)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if int(mask.sum()) < 12:
            return OCRResult.failed("no glyph pixels")

        segments = _column_segments(mask)
        height = mask.shape[0]
        stats = [
            s for s in (_segment_stats(mask, seg) for seg in segments)
            if s is not None and s["height"] >= max(3.0, 0.05 * height) and s["pixels"] >= 8
        ]
        if not stats:
            return OCRResult.failed("no segments")

        max_height = max(s["height"] for s in stats)
        baselines = [s["row2"] for s in stats if s["height"] >= 0.55 * max_height]
        baseline = float(np.median(baselines)) if baselines else float(mask.shape[0])
        templates = self._ensure_templates()

        chars: list[str] = []
        scores: list[float] = []
        for seg in stats:
            glyph = _crop_ink(mask, (seg["x1"], seg["x2"]))
            if glyph is None or glyph.size == 0:
                continue
            gh, gw = glyph.shape
            is_dot = (
                seg["height"] < 0.42 * max_height
                and seg["width"] <= max(1.35 * seg["height"], 0.30 * max_height)
                and seg["row2"] >= 0.5 * baseline
            )
            if is_dot:
                chars.append(".")
                scores.append(0.92)
                continue
            binary = cv2.resize(glyph.astype(np.float32), (24, 32), interpolation=cv2.INTER_AREA)
            binary = (binary > 0.4).astype(np.uint8)
            ranked = sorted(
                (
                    (_mask_iou(binary, template), digit)
                    for digit, template in templates.items()
                ),
                reverse=True,
            )
            best_score, best_digit = ranked[0]
            second_score = ranked[1][0] if len(ranked) > 1 else 0.0
            if best_score < 0.42:
                return OCRResult.failed(f"low glyph match ({best_score:.2f})")
            chars.append(best_digit)
            # Reward a clear margin over the runner-up digit.
            margin = max(0.0, best_score - second_score)
            scores.append(min(0.99, best_score * (0.82 + 0.18 * min(1.0, margin / 0.25))))

        text = "".join(chars)
        if not text or text.count(".") > 1:
            return OCRResult.failed(f"unparsable text {text!r}")
        if not re.fullmatch(r"\d{1,3}(?:\.\d{1,2})?", text):
            return OCRResult.failed(f"unparsable text {text!r}")
        try:
            value = float(text)
        except ValueError:
            return OCRResult.failed(f"unparsable text {text!r}")
        confidence = float(np.mean(scores)) if scores else 0.0
        return OCRResult(text=text, value=value, confidence=round(confidence, 4), ok=True)


class PaddleOCRBackend(OCR):
    """Production OCR adapter for PaddleOCR (2.x and 3.x).

    Display crops are small (a few hundred pixels wide) so they are upscaled
    before recognition -- Paddle's detector sizes text by the crop height and
    reads sub-30 px digits poorly at native resolution.

    Between 2.x and 3.x the constructor and ``ocr()`` signatures changed;
    both are probed at init so one backend serves either install.  On Windows
    the bundled oneDNN kernels currently raise
    ``ConvertPirAttribute2RuntimeAttribute not support`` for the OCR det model,
    so 3.x engines are built with ``enable_mkldnn=False`` unless explicitly
    overridden through ``vision.ocr_paddle.init``.
    """

    name = "paddle"

    def __init__(self, cfg: Config):
        from paddleocr import PaddleOCR  # lazy heavy import

        self.lang = str(cfg.get("vision.ocr_lang", "en"))
        self.upscale = float(cfg.get("vision.ocr_paddle.upscale", 2.0))
        # Inference cost grows ~quadratically with the crop's long side: a 4K
        # camera's display ROI (~2200 px) took ~58 s/frame against ~4 s at
        # 440 px.  Cap the long side so a 4K source degrades resolution
        # instead of stalling the vision loop.
        self.max_side = int(cfg.get("vision.ocr_paddle.max_side", 960))
        self.min_conf = float(cfg.get("vision.confidence.min_ocr", 0.5))
        overrides = dict(cfg.get("vision.ocr_paddle.init", {}) or {})
        self.engine = _build_paddle_engine(PaddleOCR, self.lang, overrides)
        # 3.x renamed the ``ocr()`` kwarg; keep the working call shape.
        self._legacy_call = not _supports_kwarg(PaddleOCR, "use_textline_orientation")

    def read(self, image: np.ndarray, roi: BBox) -> OCRResult:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox_to_int(roi, w, h)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return OCRResult.failed("empty display roi")
        crop = _resize_for_ocr(crop, self.upscale, self.max_side)
        try:
            raw = self.engine.ocr(crop, cls=False) if self._legacy_call else self.engine.ocr(crop)
        except TypeError:  # older/newer build with the other signature
            raw = self.engine.ocr(crop)
        texts, scores = _extract_paddle_result(raw)
        # 3.x emits empty strings / 0.0 scores for blank boxes; use only the
        # recognised text at or above ``min_ocr``.
        pairs = [
            (text, score)
            for text, score in zip(texts, scores or [1.0] * len(texts))
            if text.strip() and score >= self.min_conf
        ]
        if not pairs:
            reason = "paddle found no text" if not texts else "paddle text below min_ocr"
            return OCRResult.failed(reason)
        text = " ".join(t for t, _ in pairs)
        match = _NUMBER_RE.search(text.replace(",", "."))
        if not match:
            return OCRResult.failed(f"non-numeric text {text!r}")
        value = float(match.group(0))
        confidence = float(np.mean([s for _, s in pairs]))
        return OCRResult(text=text, value=value, confidence=round(confidence, 4), ok=True)


def _resize_for_ocr(crop: np.ndarray, upscale: float, max_side: int) -> np.ndarray:
    """Upscale small display crops but never past ``max_side`` on the long edge."""
    h, w = crop.shape[:2]
    scale = min(upscale, max_side / float(max(h, w, 1)))
    if scale <= 0 or abs(scale - 1.0) < 0.02:
        return crop
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(
        crop, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=interp
    )


def _supports_kwarg(cls, name: str) -> bool:
    import inspect

    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _build_paddle_engine(paddle_cls, lang: str, overrides: dict[str, Any]):
    """Instantiate PaddleOCR against either the 2.x or the 3.x API."""
    if _supports_kwarg(paddle_cls, "use_textline_orientation"):
        kwargs: dict[str, Any] = {
            "lang": lang,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "enable_mkldnn": False,  # oneDNN kernels crash on the det model (see class doc)
        }
        kwargs.update(overrides)
        return paddle_cls(**kwargs)
    kwargs = {"lang": lang, "use_angle_cls": False, "show_log": False}
    kwargs.update(overrides)
    try:
        return paddle_cls(**kwargs)
    except TypeError:  # 2.x build that dropped show_log
        kwargs.pop("show_log", None)
        return paddle_cls(**kwargs)


class GlmOCRBackend(OCR):
    """Zhipu GLM-OCR (``glm-ocr``) adapter over ``/paas/v4/layout_parsing``.

    The API is a synchronous HTTP call (~1.5-4 s on a display crop), so this
    backend is defensive about how often it fires:

    * results are cached per ROI and reused while the display pixels barely
      change (``skip_change_threshold``) -- but never longer than
      ``max_cache_age_s``, because pixel diffs could not separate "same
      reading, moving panel" from "new reading" on real footage;
    * ``min_interval_s`` enforces a floor between real requests per ROI.

    GLM returns no per-block confidence, so ``confidence`` is a heuristic
    derived from how many numeric candidates were found.  Treat it as a
    coarse quality flag, not a calibrated probability.

    Known limitation: ``glm-ocr`` is a document-layout model.  On a
    seven-segment LED panel it reads the segment *gaps* as extra digits -- a
    panel showing ``180`` came back as ``1818``/``1919``/``1909`` at 0.95
    confidence.  It is the wrong tool for LED segment displays; use it for
    printed/label text, and expect to swap in a seven-segment or fine-tuned
    recogniser for panel deployments.
    """

    name = "glm"

    def __init__(self, cfg: Config):
        import httpx  # already a core dependency

        self._httpx = httpx
        self.min_conf = float(cfg.get("vision.confidence.min_ocr", 0.5))
        self.api_key = cfg.get("vision.ocr_glm.api_key") or cfg.get("ocr.api_key")
        if not self.api_key:
            raise RuntimeError("GLM-OCR api key missing (set LABSCRIBE_OCR_API_KEY)")
        self.base_url = str(
            cfg.get("vision.ocr_glm.base_url", "https://open.bigmodel.cn/api/paas/v4/layout_parsing")
        )
        self.model = str(cfg.get("vision.ocr_glm.model", "glm-ocr"))
        self.timeout = float(cfg.get("vision.ocr_glm.timeout_s", 60))
        self.upscale = float(cfg.get("vision.ocr_glm.upscale", 4.0))
        self.min_interval = float(cfg.get("vision.ocr_glm.min_interval_s", 0.0))
        self.skip_threshold = float(cfg.get("vision.ocr_glm.skip_change_threshold", 4.0))
        # Pixel-change cannot separate "same reading, moving panel" from "new
        # reading" on real footage: within one reading the score reached 5.7,
        # while a 180 -> 205 change scored 0.7.  So the cache is also bounded
        # in time, which caps how long a stale reading can be served.
        self.max_cache_age = float(cfg.get("vision.ocr_glm.max_cache_age_s", 5.0))
        self._client = httpx.Client(timeout=self.timeout)
        self._cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}
        self.calls = 0

    def close(self) -> None:
        self._client.close()

    def read(self, image: np.ndarray, roi: BBox) -> OCRResult:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox_to_int(roi, w, h)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            return OCRResult.failed("empty display roi")

        key = (x1, y1, x2, y2)
        cached = self._cache.get(key)
        sample = self._display_sample(crop)
        if cached is not None:
            age = time.monotonic() - cached["ts"]
            changed = self._change(cached["sample"], sample)
            too_soon = self.min_interval > 0 and age < self.min_interval
            stale = self.max_cache_age > 0 and age >= self.max_cache_age
            if not stale and (too_soon or changed < self.skip_threshold):
                return cached["result"]

        result = self._request(crop)
        self._cache[key] = {"sample": sample, "result": result, "ts": time.monotonic()}
        return result

    # -- internals --------------------------------------------------------
    @staticmethod
    def _display_sample(crop: np.ndarray) -> np.ndarray:
        """Downscaled image that keeps *stroke* detail, not average brightness.

        A mean of absolute differences over a downscale is blind to a reading
        change: on a real panel, 180 -> 205 altered only ~2% of the pixels and
        averaged 3.0, below the 4.0 skip threshold, so a stale value was
        served.  Normalising per pixel first (so the dark background no longer
        dominates) and keeping the max makes lit-segment changes count.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lo, hi = float(np.percentile(gray, 5)), float(np.percentile(gray, 99.5))
        if hi - lo < 8:  # featureless crop: any two frames are equivalent
            return np.zeros((24, 48), np.float32)
        norm = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
        return cv2.resize(norm, (48, 24), interpolation=cv2.INTER_AREA).astype(np.float32)

    @staticmethod
    def _change(a: np.ndarray, b: np.ndarray) -> float:
        """Fraction of the display whose normalised brightness moved.

        Percent of pixels, not mean magnitude: a handful of strokes flipping
        is exactly the event of interest, and it should dominate the score.
        """
        return float((np.abs(a - b) > 0.25).mean() * 100.0)

    def _request(self, crop: np.ndarray) -> OCRResult:
        payload_crop = crop
        if self.upscale > 1.0:
            payload_crop = cv2.resize(
                crop, None, fx=self.upscale, fy=self.upscale, interpolation=cv2.INTER_CUBIC
            )
        ok, buf = cv2.imencode(".png", payload_crop)
        if not ok:
            return OCRResult.failed("png encode failed")
        data_uri = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

        self.calls += 1
        try:
            response = self._client.post(
                self.base_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "file": data_uri},
            )
        except Exception as exc:  # noqa: BLE001 - network is untrusted
            return OCRResult.failed(f"glm request failed: {type(exc).__name__}")
        if response.status_code != 200:
            return OCRResult.failed(f"glm http {response.status_code}")
        try:
            payload = response.json()
        except ValueError:
            return OCRResult.failed("glm returned non-json")

        candidates = _glm_numeric_candidates(payload)
        if not candidates:
            return OCRResult.failed("glm found no number")
        value, score = candidates[0]
        confidence = 0.95 if len(candidates) == 1 else max(0.60, 0.95 - 0.1 * len(candidates))
        text = _fmt_number(value)
        return OCRResult(
            text=text,
            value=value,
            confidence=round(min(0.99, confidence * score), 4),
            ok=True,
        )


_NUMBER_ONLY = re.compile(r"^-?\d{1,3}(?:\.\d{1,2})?$")


def _fmt_number(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".") if value != int(value) else str(int(value))


def _glm_numeric_candidates(payload: dict) -> list[tuple[float, float]]:
    """Return plausible display readings from a layout-parsing response.

    Blocks are ranked by text height (the reading is the largest text on a
    display) and by how cleanly the block parses to a plain decimal.  The
    second element is that cleanliness score, folded into confidence.
    """
    blocks: list[tuple[float, str]] = []
    for row in payload.get("layout_details") or []:
        for el in row or []:
            if not isinstance(el, dict) or el.get("label") not in (None, "text"):
                continue
            content = str(el.get("content") or "")
            bbox = el.get("bbox_2d") or [0, 0, 0, 0]
            try:
                height = abs(float(bbox[3]) - float(bbox[1]))
            except (TypeError, ValueError, IndexError):
                height = 0.0
            blocks.append((height, content))

    if not blocks:
        md = str(payload.get("md_results") or "")
        blocks = [(0.0, line) for line in md.splitlines()]
    if not blocks:
        return []

    ranked: list[tuple[float, float]] = []
    for height, content in blocks:
        cleaned = re.sub(r"[^\d.\-]", "", content.replace(" ", ""))
        matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
        if not matches:
            continue
        for raw in matches:
            if raw in ("-", ".", ""):
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            score = 1.0 if _NUMBER_ONLY.fullmatch(raw) else 0.55
            ranked.append((value, score + height))
    if not ranked:
        return []
    ranked.sort(key=lambda item: item[1], reverse=True)
    return [(value, min(1.0, 0.55 + score * 0.9)) for value, score in ranked]




def _extract_paddle_result(raw) -> tuple[list[str], list[float]]:
    """Normalise both PaddleOCR result shapes into ``(texts, scores)``.

    PaddleOCR 2.x returns ``[[box, (text, score)], ...]``; 3.x returns a list of
    dicts carrying ``rec_texts``/``rec_scores`` (or ``texts``/``scores``).
    Anything unexpected is walked defensively instead of raising.
    """
    texts: list[str] = []
    scores: list[float] = []
    stack = [raw]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key in ("rec_texts", "texts"):
                if key in item and isinstance(item[key], list):
                    texts.extend(str(t) for t in item[key])
            for key in ("rec_scores", "scores"):
                if key in item and isinstance(item[key], list):
                    scores.extend(float(s) for s in item[key])
            stack.extend(
                v
                for k, v in item.items()
                if k not in ("rec_texts", "texts", "rec_scores", "scores")
            )
        elif isinstance(item, (list, tuple)):
            if len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], (int, float)):
                texts.append(item[0])
                scores.append(float(item[1]))
            else:
                stack.extend(item)
    return texts, scores


def _column_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    cols = (mask.sum(axis=0) > 0).astype(np.int8)
    height = mask.shape[0]
    segments: list[list[int]] = []
    start = None
    for x, active in enumerate(cols):
        if active and start is None:
            start = x
        elif not active and start is not None:
            segments.append([start, x])
            start = None
    if start is not None:
        segments.append([start, len(cols)])
    if not segments:
        return []
    merged = [segments[0]]
    gap_limit = max(1, int(0.025 * height))
    for seg in segments[1:]:
        if seg[0] - merged[-1][1] <= gap_limit:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)
    return [(a, b) for a, b in merged if b > a]


def _segment_stats(mask: np.ndarray, seg: tuple[int, int]) -> dict | None:
    x1, x2 = seg
    sub = mask[:, x1:x2]
    rows = np.where(sub.any(axis=1))[0]
    if len(rows) == 0:
        return None
    return {
        "x1": x1,
        "x2": x2,
        "width": x2 - x1,
        "row1": int(rows.min()),
        "row2": int(rows.max()),
        "height": int(rows.max() - rows.min() + 1),
        "pixels": int(sub.sum()),
    }


def _segment_height(mask: np.ndarray, seg: tuple[int, int]) -> int:
    stats = _segment_stats(mask, seg)
    return stats["height"] if stats else 0


def _crop_ink(mask: np.ndarray, seg: tuple[int, int]) -> np.ndarray | None:
    sub = mask[:, seg[0] : seg[1]]
    rows = np.where(sub.any(axis=1))[0]
    if len(rows) == 0:
        return None
    return sub[rows.min() : rows.max() + 1, :]


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def build_ocr(cfg: Config) -> OCR:
    mode = str(cfg.get("vision.ocr", "auto")).lower()
    if mode == "template":
        return TemplateOCR(cfg)
    if mode == "glm":
        return GlmOCRBackend(cfg)
    if mode in ("paddle", "auto"):
        # ``auto`` means "use Paddle when this run is actually on real
        # footage".  Switching the synthetic demo onto Paddle just because
        # it happens to be installed would make the offline/eval backends
        # non-deterministic, which is the one thing ``auto`` must not do.
        if mode == "auto" and not _ocr_auto_should_upgrade(cfg):
            return TemplateOCR(cfg)
        try:
            engine = PaddleOCRBackend(cfg)
            if mode == "auto":
                log.warning("vision.ocr=auto: using PaddleOCR backend")
            return engine
        except Exception as exc:  # noqa: BLE001
            if mode == "paddle":
                raise
            log.warning("PaddleOCR unavailable (%s); falling back to template OCR", exc)
    return TemplateOCR(cfg)


def _ocr_auto_should_upgrade(cfg: Config) -> bool:
    """True only for non-synthetic sources or an explicit demo opt-out.

    The synthetic source renders text with a known font, which template OCR
    matches exactly; Paddle is slower and occasionally less accurate there.
    """
    source = str(cfg.get("vision.source", "synthetic")).lower()
    if source != "synthetic":
        return True
    return bool(cfg.get("vision.ocr_auto_on_synthetic", False))
