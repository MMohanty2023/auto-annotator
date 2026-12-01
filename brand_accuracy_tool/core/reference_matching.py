"""Manual Reference to Auto Annotation engine (kept strictly separate from official model accuracy)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from adapters.manual_annotation_adapter import ManualAnnotationAdapter


def _compute_image_descriptor(image_path: str | Path) -> np.ndarray | None:
    """Compute a compact HSV + edge histogram feature vector for similarity matching."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    img_small = cv2.resize(img, (160, 160))
    hsv = cv2.cvtColor(img_small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).flatten()
    norm = np.linalg.norm(hist)
    return (hist / norm) if norm > 0 else hist


def suggest_annotations_from_references(
    reference_records: List[Dict[str, Any]],
    target_images: List[Dict[str, Any]],
    model_adapter=None,
    review_threshold: float = 0.70,
    progress_cb=None,
) -> List[Dict[str, Any]]:
    """
    Workflow:
      1. Use manually verified reference examples & their labels/boxes.
      2. Compute visual similarity (HSV histogram cosine + existing visual alignment
         from annotation_core.py if reference has boxes) and optionally query the
         connected model for corroboration.
      3. Suggest brand/category/logo/symbol & boxes for remaining images.
      4. Mark suggestions below review_threshold as 'Needs Manual Review'.
    """
    manual_adapter = ManualAnnotationAdapter()
    ref_features = []
    for ref in reference_records:
        feat = _compute_image_descriptor(ref["image_path"])
        if feat is not None:
            ref_features.append((ref, feat))

    suggestions: List[Dict[str, Any]] = []
    total = len(target_images)
    ref_paths = {r["image_path"] for r in reference_records}

    for idx, img in enumerate(target_images, 1):
        t_path = img["image_path"]
        if t_path in ref_paths:
            if progress_cb:
                progress_cb(idx, total, img["image_name"])
            continue

        t_feat = _compute_image_descriptor(t_path)
        best_ref = None
        best_sim = 0.0
        if t_feat is not None:
            for ref, r_feat in ref_features:
                sim = float(np.dot(t_feat, r_feat))
                if sim > best_sim:
                    best_sim = sim
                    best_ref = ref

        transferred_boxes = []
        alignment_score = 0.0
        align_reason = ""
        if best_ref and best_ref.get("boxes"):
            try:
                transferred_boxes, alignment_score, align_reason = manual_adapter.transfer_reference_to_target(
                    best_ref["image_path"], t_path, best_ref["boxes"]
                )
            except Exception as exc:
                align_reason = str(exc)

        model_brand = None
        model_conf = None
        if model_adapter is not None and getattr(model_adapter, "connected", False):
            pred = model_adapter.predict(t_path)
            model_brand = pred.get("predicted_brand")
            model_conf = pred.get("confidence")

        combined_conf = max(best_sim, alignment_score) if alignment_score > 0 else best_sim
        needs_review = combined_conf < review_threshold

        suggestions.append({
            "image_name": img["image_name"],
            "image_path": t_path,
            "folder_name": img.get("folder_name", ""),
            "matched_reference": Path(best_ref["image_path"]).name if best_ref else "",
            "suggested_brand": best_ref.get("brand_name", "") if best_ref else "",
            "suggested_brand_id": best_ref.get("brand_id", "") if best_ref else "",
            "suggested_category": best_ref.get("category", "") if best_ref else "",
            "suggested_logo": best_ref.get("logo_name", "") if best_ref else "",
            "suggested_symbol": best_ref.get("symbol_name", "") if best_ref else "",
            "similarity_score": round(best_sim, 4),
            "alignment_score": round(alignment_score, 4),
            "combined_confidence": round(combined_conf, 4),
            "transferred_boxes": transferred_boxes,
            "alignment_reason": align_reason,
            "model_corroboration": model_brand or "N/A",
            "model_confidence": model_conf,
            "review_status": "Needs Manual Review" if needs_review else "High-Match Suggestion (Unverified)",
        })

        if progress_cb:
            progress_cb(idx, total, img["image_name"])

    return suggestions
