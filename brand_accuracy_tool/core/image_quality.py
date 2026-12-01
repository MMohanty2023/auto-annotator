"""Image quality analysis: blur, resolution, brightness, contrast, corruption, duplicates, and 0-100 scoring."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


def _dhash(gray: np.ndarray, hash_size: int = 8) -> str:
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return "".join("1" if v else "0" for v in diff.flatten())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_single_image(
    image_path: str | Path,
    blur_threshold: float = 100.0,
    min_w: int = 200,
    min_h: int = 200,
    brightness_low: float = 40.0,
    brightness_high: float = 220.0,
    contrast_low: float = 25.0,
) -> Dict[str, Any]:
    """
    Analyze one image and compute a documented 0-100 quality score:
      - Start at 100
      - Corrupted / unreadable -> score 0
      - Blur < blur_threshold -> up to -30
      - Low resolution (< min_w or < min_h) -> up to -25
      - Poor brightness (< brightness_low or > brightness_high) -> -15
      - Low contrast (< contrast_low) -> -15
      - Extreme aspect ratio (< 0.2 or > 5.0) -> -10
      - High border-edge density (cropped logo / busy background heuristic) -> -5
    Categories: Good Quality (>=75), Medium Quality (45-74), Poor Quality (<45).
    """
    p = Path(image_path)
    try:
        file_size = p.stat().st_size
    except OSError:
        file_size = 0

    img = cv2.imread(str(p))
    if img is None or img.size == 0:
        return {
            "image_name": p.name,
            "image_path": str(p),
            "corrupted": True,
            "width": 0,
            "height": 0,
            "file_size_kb": round(file_size / 1024.0, 2),
            "aspect_ratio": 0.0,
            "blur_score": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "edge_crop_risk": "Unknown",
            "background_interference": "Unknown",
            "sha256": "",
            "dhash": "",
            "is_duplicate": False,
            "duplicate_of": "",
            "quality_score": 0.0,
            "quality_category": "Poor Quality",
            "issues": "Corrupted / unreadable image",
        }

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    aspect = round(w / max(1, h), 3)

    # Border edge density heuristic for cropped logo / background clutter
    edges = cv2.Canny(gray, 80, 180)
    border_band = max(2, min(h, w) // 20)
    border_mask = np.zeros_like(edges, dtype=bool)
    border_mask[:border_band, :] = True
    border_mask[-border_band:, :] = True
    border_mask[:, :border_band] = True
    border_mask[:, -border_band:] = True
    border_edge_ratio = float(np.mean(edges[border_mask] > 0))
    total_edge_ratio = float(np.mean(edges > 0))

    issues = []
    score = 100.0

    if blur_var < blur_threshold:
        penalty = min(30.0, 30.0 * (1.0 - blur_var / max(1.0, blur_threshold)))
        score -= max(10.0, penalty)
        issues.append("Blurry")

    if w < min_w or h < min_h:
        score -= 25.0
        issues.append("Low Resolution")

    if brightness < brightness_low:
        score -= 15.0
        issues.append("Too Dark / Poor Visibility")
    elif brightness > brightness_high:
        score -= 15.0
        issues.append("Overexposed / Poor Visibility")

    if contrast < contrast_low:
        score -= 15.0
        issues.append("Low Contrast")

    if aspect < 0.2 or aspect > 5.0:
        score -= 10.0
        issues.append("Extreme Aspect Ratio")

    cropped_risk = "High" if border_edge_ratio > 0.18 else "Low"
    if cropped_risk == "High":
        score -= 5.0
        issues.append("Possible Cropped Logo/Subject")

    bg_interference = "High" if total_edge_ratio > 0.22 else ("Moderate" if total_edge_ratio > 0.12 else "Low")
    if bg_interference == "High":
        score -= 5.0
        issues.append("Background Interference")

    score = max(0.0, min(100.0, round(score, 1)))
    if score >= 75.0:
        cat = "Good Quality"
    elif score >= 45.0:
        cat = "Medium Quality"
    else:
        cat = "Poor Quality"

    return {
        "image_name": p.name,
        "image_path": str(p),
        "corrupted": False,
        "width": int(w),
        "height": int(h),
        "file_size_kb": round(file_size / 1024.0, 2),
        "aspect_ratio": aspect,
        "blur_score": round(blur_var, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "edge_crop_risk": cropped_risk,
        "background_interference": bg_interference,
        "sha256": _sha256(p),
        "dhash": _dhash(gray),
        "is_duplicate": False,
        "duplicate_of": "",
        "quality_score": score,
        "quality_category": cat,
        "issues": ", ".join(issues) if issues else "None",
    }


def analyze_dataset_quality(
    records: List[Dict[str, Any]],
    progress_cb=None,
    **thresholds,
) -> List[Dict[str, Any]]:
    """Analyze quality and detect exact/near duplicates across a list of image records."""
    results: List[Dict[str, Any]] = []
    seen_sha: Dict[str, str] = {}
    seen_dhash: Dict[str, str] = {}
    total = len(records)

    for idx, rec in enumerate(records, 1):
        res = analyze_single_image(rec["image_path"], **thresholds)
        res["folder_name"] = rec.get("folder_name", "")
        if not res["corrupted"]:
            sha = res["sha256"]
            dh = res["dhash"]
            if sha in seen_sha:
                res["is_duplicate"] = True
                res["duplicate_of"] = seen_sha[sha]
                res["issues"] = (res["issues"] + ", Exact Duplicate").lstrip("None, ")
            elif dh in seen_dhash:
                res["is_duplicate"] = True
                res["duplicate_of"] = seen_dhash[dh]
                res["issues"] = (res["issues"] + ", Near Duplicate").lstrip("None, ")
            else:
                seen_sha[sha] = res["image_path"]
                seen_dhash[dh] = res["image_path"]
        results.append(res)
        if progress_cb:
            progress_cb(idx, total, res["image_name"])
    return results
