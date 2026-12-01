"""Accuracy evaluation engine with brand normalization, multiclass metrics, and strict GT rules."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def normalize_brand_name(name: Optional[str]) -> str:
    """
    Normalize case, accents, punctuation, and whitespace for brand comparison
    (e.g., 'Coca-Cola' and 'coca cola' both become 'coca cola').
    Does NOT merge genuinely different brands.
    """
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compare_brand_labels(actual: Optional[str], predicted: Optional[str], normalize: bool = True) -> bool:
    """Return True if actual and predicted brand labels match."""
    if not actual or not predicted:
        return False
    if str(predicted).strip().upper() == "NO DETECTION":
        return False
    if normalize:
        a = normalize_brand_name(actual)
        p = normalize_brand_name(predicted)
        return bool(a) and a == p
    return str(actual).strip().lower() == str(predicted).strip().lower()


def classify_confidence_tier(conf: Optional[float], high_thresh: float = 0.90, med_thresh: float = 0.70) -> str:
    """Categorize confidence into High / Medium / Low / N/A."""
    if conf is None:
        return "N/A"
    if conf >= high_thresh:
        return "High"
    if conf >= med_thresh:
        return "Medium"
    return "Low"


def evaluate_predictions(
    rows: List[Dict[str, Any]],
    high_thresh: float = 0.90,
    med_thresh: float = 0.70,
    normalize_brands: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate model predictions strictly against verified Ground Truth.
    Missing GT and unverified labels are excluded from the official accuracy denominator.
    """
    total_images = len(rows)
    verified_rows = [
        r for r in rows
        if r.get("gt_verified") and str(r.get("actual_brand", "")).strip()
    ]
    missing_gt_rows = [r for r in rows if r.get("gt_status") == "GROUND TRUTH MISSING"]
    unverified_rows = [r for r in rows if not r.get("gt_verified")]

    y_true: List[str] = []
    y_pred: List[str] = []
    top3_hits = 0
    top3_total = 0

    correct_count = 0
    incorrect_count = 0

    for r in verified_rows:
        actual = str(r.get("actual_brand", "")).strip()
        predicted = str(r.get("predicted_brand") or "NO DETECTION").strip()
        is_corr = compare_brand_labels(actual, predicted, normalize=normalize_brands)
        r["is_correct"] = is_corr
        if is_corr:
            correct_count += 1
        else:
            incorrect_count += 1

        a_norm = normalize_brand_name(actual) if normalize_brands else actual
        p_norm = normalize_brand_name(predicted) if (normalize_brands and predicted != "NO DETECTION") else predicted
        y_true.append(a_norm)
        y_pred.append(p_norm or "NO DETECTION")

        # Every verified image is in the Top-3 denominator; an image with NO DETECTION
        # (empty top-3) is a miss, not excluded (excluding it would inflate Top-3 accuracy).
        top3 = r.get("top3_predictions") or []
        top3_total += 1
        if is_corr or any(
            compare_brand_labels(actual, item.get("brand"), normalize=normalize_brands) for item in top3[:3]
        ):
            top3_hits += 1

    for r in rows:
        if not r.get("gt_verified"):
            r["is_correct"] = None

    denom = len(verified_rows)
    overall_accuracy = (correct_count / denom * 100.0) if denom > 0 else 0.0
    top3_accuracy = (top3_hits / top3_total * 100.0) if top3_total > 0 else None
    gt_coverage = (denom / total_images * 100.0) if total_images > 0 else 0.0

    # Model confidence is averaged only over images where the model actually predicted a brand
    # (a NO DETECTION result has no confidence to report). This is NOT accuracy.
    confs = [
        float(r["confidence"]) for r in rows
        if r.get("confidence") is not None
        and str(r.get("predicted_brand") or "").strip()
        and str(r.get("predicted_brand")).strip().upper() != "NO DETECTION"
    ]
    avg_confidence = (sum(confs) / len(confs) * 100.0) if confs else 0.0

    if denom > 0:
        labels = sorted(set(y_true) | set(y_pred))
        # Macro/weighted averages run over the true brands only. Predicted-only labels
        # (e.g. 'NO DETECTION' or a brand absent from Ground Truth) still count as errors
        # through the true brands' recall, but are not averaged in as fake zero-support classes.
        true_labels = sorted(set(y_true))
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=true_labels, average="macro", zero_division=0
        )
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=true_labels, average="weighted", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    else:
        labels, prec_m, rec_m, f1_m, prec_w, rec_w, f1_w, cm = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, []

    # Brand-wise breakdown
    brand_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in verified_rows:
        brand_groups[str(r.get("actual_brand", "")).strip()].append(r)

    per_class_p, per_class_r, per_class_f1, _ = (
        precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
        if denom > 0 else ([], [], [], [])
    )
    label_to_prf = {
        lbl: (float(p) * 100, float(rec) * 100, float(f1) * 100)
        for lbl, p, rec, f1 in zip(labels, per_class_p, per_class_r, per_class_f1)
    }

    brand_wise = []
    for brand, items in sorted(brand_groups.items()):
        b_total = len(items)
        b_corr = sum(1 for x in items if x.get("is_correct"))
        b_inc = b_total - b_corr
        b_confs = [float(x["confidence"]) for x in items if x.get("confidence") is not None]
        b_low = sum(1 for c in b_confs if c < med_thresh)
        wrong_preds = Counter(
            str(x.get("predicted_brand") or "NO DETECTION")
            for x in items if not x.get("is_correct")
        )
        common_wrong = wrong_preds.most_common(1)[0][0] if wrong_preds else "-"
        norm_key = normalize_brand_name(brand) if normalize_brands else brand
        p_val, r_val, f1_val = label_to_prf.get(norm_key, (0.0, 0.0, 0.0))
        brand_wise.append({
            "Brand Name": brand,
            "Brand ID": items[0].get("actual_brand_id", ""),
            "Category": items[0].get("actual_category", ""),
            "Supplier": items[0].get("supplier_name", ""),
            "Total Images": b_total,
            "Correct": b_corr,
            "Incorrect": b_inc,
            "Accuracy (%)": round(b_corr / b_total * 100.0, 2) if b_total else 0.0,
            "Precision (%)": round(p_val, 2),
            "Recall (%)": round(r_val, 2),
            "F1 Score (%)": round(f1_val, 2),
            "Avg Confidence (%)": round((sum(b_confs) / len(b_confs) * 100.0), 2) if b_confs else 0.0,
            "Most Common Wrong Prediction": common_wrong,
            "Low Confidence Images": b_low,
        })

    # Folder-wise breakdown
    folder_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        folder_groups[r.get("relative_folder") or r.get("folder_name") or "root"].append(r)

    folder_wise = []
    for folder, items in sorted(folder_groups.items()):
        f_total = len(items)
        f_ver = [x for x in items if x.get("gt_verified")]
        f_corr = sum(1 for x in f_ver if x.get("is_correct"))
        f_inc = len(f_ver) - f_corr
        f_miss = sum(1 for x in items if x.get("gt_status") == "GROUND TRUTH MISSING")
        f_confs = [float(x["confidence"]) for x in items if x.get("confidence") is not None]
        f_low = sum(1 for c in f_confs if c < med_thresh)
        f_ann = sum(1 for x in items if x.get("annotation_status") and x.get("annotation_status") != "Not Annotated")
        folder_wise.append({
            "Folder": folder,
            "Total Images": f_total,
            "Verified Images": len(f_ver),
            "Correct": f_corr,
            "Incorrect": f_inc,
            "Accuracy (%)": round(f_corr / len(f_ver) * 100.0, 2) if f_ver else 0.0,
            "Avg Confidence (%)": round(sum(f_confs) / len(f_confs) * 100.0, 2) if f_confs else 0.0,
            "Missing Ground Truth": f_miss,
            "Annotated Images": f_ann,
            "Unannotated Images": f_total - f_ann,
            "Low Confidence Images": f_low,
        })

    # Category-wise breakdown (only where verified category GT exists)
    cat_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in verified_rows:
        cat = str(r.get("actual_category") or "").strip()
        if cat:
            cat_groups[cat].append(r)
    category_wise = []
    for cat, items in sorted(cat_groups.items()):
        c_corr = sum(1 for x in items if x.get("is_correct"))
        category_wise.append({
            "Category": cat,
            "Verified Images": len(items),
            "Correct": c_corr,
            "Incorrect": len(items) - c_corr,
            "Accuracy (%)": round(c_corr / len(items) * 100.0, 2),
        })

    # Separate Logo & Symbol accuracy (only if verified GT exists)
    logo_gt = [r for r in verified_rows if str(r.get("actual_logo") or "").strip()]
    logo_accuracy = (
        sum(1 for r in logo_gt if compare_brand_labels(r["actual_logo"], r.get("predicted_logo"), normalize_brands))
        / len(logo_gt) * 100.0
    ) if logo_gt else None

    sym_gt = [r for r in verified_rows if str(r.get("actual_symbol") or "").strip()]
    symbol_accuracy = (
        sum(1 for r in sym_gt if compare_brand_labels(r["actual_symbol"], r.get("predicted_symbol"), normalize_brands))
        / len(sym_gt) * 100.0
    ) if sym_gt else None

    return {
        "total_images": total_images,
        "verified_images": denom,
        "missing_gt_count": len(missing_gt_rows),
        "unverified_count": len(unverified_rows),
        "ground_truth_coverage": round(gt_coverage, 2),
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "overall_accuracy": round(overall_accuracy, 2),
        "top1_accuracy": round(overall_accuracy, 2),
        "top3_accuracy": round(top3_accuracy, 2) if top3_accuracy is not None else None,
        "precision_macro": round(float(prec_m) * 100.0, 2),
        "recall_macro": round(float(rec_m) * 100.0, 2),
        "f1_macro": round(float(f1_m) * 100.0, 2),
        "precision_weighted": round(float(prec_w) * 100.0, 2),
        "recall_weighted": round(float(rec_w) * 100.0, 2),
        "f1_weighted": round(float(f1_w) * 100.0, 2),
        "avg_confidence": round(avg_confidence, 2),
        "detected_images": len(confs),
        "logo_accuracy": round(logo_accuracy, 2) if logo_accuracy is not None else None,
        "symbol_accuracy": round(symbol_accuracy, 2) if symbol_accuracy is not None else None,
        "brand_wise": brand_wise,
        "folder_wise": folder_wise,
        "category_wise": category_wise,
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm,
    }
