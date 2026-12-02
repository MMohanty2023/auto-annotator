"""Packaging detection, logo detection + brand classification, SAM segmentation."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .models import class_names, device, is_general_coco, load_sam, load_yolo, model_config, role_status

# Keywords that map a custom packaging model's class names to packaging types.
_PACKAGING_KEYWORDS = [
    ("energy", "energy_drink_can"), ("beer can", "beer_can"), ("beer bottle", "beer_bottle"),
    ("wine", "wine_bottle"), ("spirit", "spirits_bottle"), ("water", "water_bottle"),
    ("juice", "juice_carton"), ("milk", "milk_carton"), ("carton", "juice_carton"),
    ("box", "beverage_box"), ("glass", "glass_bottle"), ("plastic", "plastic_bottle"),
    ("pet", "plastic_bottle"), ("can", "aluminium_can"), ("bottle", "glass_bottle"),
]


def packaging_type_for(name: str) -> str:
    lowered = str(name).lower()
    for keyword, ptype in _PACKAGING_KEYWORDS:
        if keyword in lowered:
            return ptype
    return "other"


def detect_packaging(image: np.ndarray) -> list[dict]:
    """[{'box', 'packaging', 'confidence', 'method'}] or [] when no model is available."""
    cfg = model_config()["packaging"]
    if role_status("packaging")["state"] != "available":
        return []
    model = load_yolo(cfg["path"])
    names = class_names(model)
    general = is_general_coco(names)
    result = model.predict(image, conf=float(cfg.get("confidence", 0.35)), device=device(), verbose=False)[0]
    found = []
    for box in result.boxes or []:
        name = str(names.get(int(box.cls[0]), "")).lower()
        if general:
            # General model: 'bottle' -> bottle, 'cup' is how it sees most cans.
            if name == "bottle":
                ptype = "glass_bottle"
            elif name == "cup":
                ptype = "aluminium_can"
            else:
                continue
        else:
            ptype = packaging_type_for(name)
        found.append({"box": tuple(float(v) for v in box.xyxy[0].tolist()), "packaging": ptype,
                      "confidence": float(box.conf[0]),
                      "method": ("pretrained COCO " if general else "packaging model ") + name})
    return found


def detect_logos(image: np.ndarray, brands_by_name: dict, reference_logos: dict,
                 candidate_brand_ids: Optional[list[int]] = None) -> list[dict]:
    """Detect graphical logos.

    1. A configured logo model (YOLO) is used when available; class names that
       match a master brand give its Brand ID, generic 'logo' classes stay unknown.
    2. Otherwise, brand logo reference images are searched for at any size /
       polarity. This locates logos but cannot prove identity, so the brand is
       only assigned when the best brand clearly beats the others, and every
       result stays 'pending' for review.
    Returns [{'box', 'brand_id' or None, 'confidence', 'method'}].
    """
    cfg = model_config()["logo"]
    if role_status("logo")["state"] == "available":
        model = load_yolo(cfg["path"])
        names = class_names(model)
        result = model.predict(image, conf=float(cfg.get("confidence", 0.35)), device=device(), verbose=False)[0]
        found = []
        for box in result.boxes or []:
            name = str(names.get(int(box.cls[0]), ""))
            brand = brands_by_name.get(name.lower())
            found.append({"box": tuple(float(v) for v in box.xyxy[0].tolist()),
                          "brand_id": brand["id"] if brand else None,
                          "confidence": float(box.conf[0]), "method": f"logo model: {name}"})
        return found
    return _reference_logo_search(image, reference_logos, candidate_brand_ids)


def _reference_logo_search(image, reference_logos: dict, candidate_brand_ids) -> list[dict]:
    from annotation_core import _shape_search   # any-size / any-polarity matcher
    from beviq.core.image_io import read_image
    target = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scores = []
    for brand_id, paths in reference_logos.items():
        if candidate_brand_ids and brand_id not in candidate_brand_ids:
            continue
        for path in paths:
            logo = read_image(path)
            if logo is None:
                continue
            gray = cv2.cvtColor(logo, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            box, score, _ = _shape_search(gray, target, {"x1": 0, "y1": 0, "x2": w, "y2": h})
            if box is not None:
                scores.append((score, brand_id, box))
    if not scores:
        return []
    scores.sort(key=lambda s: -s[0])
    best_score, best_brand, box = scores[0]
    runner_up = next((s for s in scores[1:] if s[1] != best_brand), None)
    clear = best_score >= 0.80 and (runner_up is None or best_score - runner_up[0] >= 0.05)
    return [{"box": (box["x1"], box["y1"], box["x2"], box["y2"]),
             "brand_id": best_brand if clear else None, "confidence": round(best_score, 3),
             "method": "logo reference match" + ("" if clear else " (brand uncertain)")}]


def segment_boxes(image: np.ndarray, boxes: list[tuple]) -> list[Optional[list]]:
    """Box-prompted SAM masks -> polygons in pixel coordinates (None where it fails)."""
    if not boxes or role_status("segmentation")["state"] != "available":
        return [None] * len(boxes)
    sam = load_sam(model_config()["segmentation"]["path"])
    results = sam.predict(image, bboxes=[list(map(float, b)) for b in boxes], device=device(), verbose=False)
    masks = results[0].masks
    if masks is None:
        return [None] * len(boxes)
    polygons = []
    for mask in masks.data.cpu().numpy():
        mask = (mask > 0.5).astype(np.uint8)
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            polygons.append(None)
            continue
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 25:
            polygons.append(None)
            continue
        approx = cv2.approxPolyDP(contour, 0.004 * cv2.arcLength(contour, True), True)
        points = [[float(p[0][0]), float(p[0][1])] for p in approx]
        polygons.append(points if len(points) >= 3 else None)
    polygons += [None] * (len(boxes) - len(polygons))
    return polygons[:len(boxes)]
