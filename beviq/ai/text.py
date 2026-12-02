"""OCR engine, brand-name matching and volume extraction."""

from __future__ import annotations

import re
import threading
import time
from typing import Optional

import cv2
import numpy as np

import auto_annotate as legacy_ocr  # proven matching strategies + preprocessing variants
from .models import model_config

_reader = None
_reader_lock = threading.Lock()


def get_reader():
    global _reader
    with _reader_lock:
        if _reader is None:
            import easyocr
            cfg = model_config()["ocr"]
            _reader = easyocr.Reader(cfg.get("languages", ["en"]), gpu=bool(cfg.get("gpu")))
        return _reader


class OCREngine:
    """EasyOCR with downscaling of large photos and optional fallback passes."""

    def __init__(self, max_side: int = 1600, fallback_seconds: float = 30.0):
        self.max_side = max_side
        self.fallback_seconds = fallback_seconds

    def read(self, image: np.ndarray, with_fallbacks: bool = False) -> list[dict]:
        """Return [{'box': (x1,y1,x2,y2) in full-image pixels, 'text', 'confidence'}]."""
        cfg = model_config()["ocr"]
        conf = float(cfg.get("confidence", 0.25))
        h, w = image.shape[:2]
        shrink = min(1.0, self.max_side / float(max(h, w)))
        work = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) \
            if shrink < 1 else image
        reader = get_reader()
        items = legacy_ocr.run_ocr(reader, work, conf, paragraph=False)
        if with_fallbacks:
            deadline = time.monotonic() + self.fallback_seconds
            seen = {i["text"] for i in items}
            wh, ww = work.shape[:2]
            for _, variant in legacy_ocr.preprocess_variants(work):
                if time.monotonic() > deadline:
                    break
                vh, vw = variant.shape[:2]
                extra = legacy_ocr.run_ocr(reader, variant, conf * 0.6, paragraph=False)
                if (vw, vh) != (ww, wh):
                    legacy_ocr.scale_boxes(extra, ww / vw, wh / vh)
                for item in extra:
                    if item["text"] not in seen:
                        seen.add(item["text"])
                        items.append(item)
        if shrink < 1:
            legacy_ocr.scale_boxes(items, 1 / shrink, 1 / shrink)
        return items


# ---------------------------------------------------------------- brands
def match_brands(items: list[dict], brands: list[dict], image_w: int, image_h: int,
                 threshold: Optional[int] = None) -> list[dict]:
    """Match OCR text to master brand names/aliases.

    Irrelevant text (ingredients, addresses...) is ignored because only text
    that matches a brand name or alias is kept. Uses the five proven matching
    strategies from auto_annotate.py, including the rule that rejects tiny
    fragments ('E' for Heineken). Several occurrences of a brand are returned.
    """
    threshold = int(threshold or model_config()["ocr"].get("match_threshold", 80))
    results = []
    for brand in brands:
        if not brand.get("active", True):
            continue
        for keyword in [brand["name"], *brand.get("aliases", [])]:
            if not legacy_ocr.normalize(keyword):
                continue
            for match in legacy_ocr.find_keyword(items, keyword, image_w, image_h,
                                                 threshold=threshold, partial_threshold=threshold):
                results.append({"brand_id": brand["id"], "brand": brand["name"], "box": match["box"],
                                "score": float(match["score"]) / 100.0, "text": match["matched_text"]})
            # Extra occurrences: every OCR line that strictly matches the keyword.
            for item in items:
                s = legacy_ocr.strict_score(keyword, item["text"])
                if s >= max(threshold, 85):
                    results.append({"brand_id": brand["id"], "brand": brand["name"], "box": item["box"],
                                    "score": s / 100.0, "text": item["text"]})
    return _dedupe(results)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _dedupe(results: list[dict]) -> list[dict]:
    """Keep the best-scoring match where several overlap (same place, any brand)."""
    kept = []
    for r in sorted(results, key=lambda r: -r["score"]):
        if all(_iou(r["box"], k["box"]) < 0.5 for k in kept):
            kept.append(r)
    return kept


# ---------------------------------------------------------------- volume
_VOLUME = re.compile(
    r"(?<![\d.,])(\d{1,4}(?:[.,]\d{1,3})?)\s*(ml|m1|mi|cl|ltr|litres?|liters?|l|fl\.?\s*oz|oz)\b",
    re.IGNORECASE)
_TO_ML = {"ml": 1, "m1": 1, "mi": 1, "cl": 10, "l": 1000, "ltr": 1000, "litre": 1000,
          "litres": 1000, "liter": 1000, "liters": 1000, "oz": 29.5735, "floz": 29.5735}
COMMON_SIZES_ML = [150, 180, 200, 250, 275, 300, 330, 355, 375, 440, 473, 500, 568, 600,
                   650, 700, 750, 1000, 1250, 1500, 1750, 2000, 2250, 3000, 5000]


def parse_volume(text: str) -> Optional[dict]:
    """'330 ml' / '1.5L' / '75cl' / '12 fl oz' -> {'ml': 330.0, 'text': ..., 'snapped': bool}."""
    best = None
    for m in _VOLUME.finditer(text.replace("O", "0") if re.search(r"\dO", text) else text):
        number = float(m.group(1).replace(",", "."))
        unit = re.sub(r"[\s.]", "", m.group(2).lower())
        unit = "floz" if unit.startswith("floz") else unit
        ml = number * _TO_ML.get(unit, 0)
        if not 50 <= ml <= 5000:          # validation: realistic beverage sizes only
            continue
        nearest = min(COMMON_SIZES_ML, key=lambda s: abs(s - ml))
        snapped = abs(nearest - ml) <= max(2.0, ml * 0.02)
        candidate = {"ml": float(nearest if snapped else round(ml, 1)), "text": m.group(0),
                     "snapped": snapped}
        if best is None or (candidate["snapped"] and not best["snapped"]):
            best = candidate
    return best


def extract_volumes(items: list[dict]) -> list[dict]:
    """Volume readings found in OCR items: [{'ml', 'text', 'box'}]."""
    found = []
    joined = []
    for item in items:
        v = parse_volume(item["text"])
        if v:
            found.append({**v, "box": item["box"]})
        joined.append(item)
    if not found:  # number and unit may be separate OCR boxes ("500" "ml")
        ordered = sorted(joined, key=lambda i: (round(i["box"][1] / 20), i["box"][0]))
        for a, b in zip(ordered, ordered[1:]):
            v = parse_volume(f"{a['text']} {b['text']}")
            if v:
                box = (min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                       max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3]))
                found.append({**v, "box": box})
    return found
