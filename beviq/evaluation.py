"""Model evaluation against manually verified ground truth.

Ground truth = annotations a human approved (manual, imported+approved or AI+approved).
Predictions  = annotations produced by AI (approved, rejected or edited).
Only images whose review is finished (no pending annotations) are evaluated.
Folder names are never used as ground truth.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from beviq.data.store import AnnotationStore, bbox_of


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _mask(shape, coords, size=512):
    mask = np.zeros((size, size), np.uint8)
    if shape == "polygon":
        pts = np.array([[x * size, y * size] for x, y in coords], np.int32)
        cv2.fillPoly(mask, [pts], 1)
    else:
        x1, y1, x2, y2 = (int(round(v * size)) for v in coords)
        mask[y1:y2, x1:x2] = 1
    return mask


def mask_iou_dice(a: dict, b: dict) -> tuple[float, float]:
    ma, mb = _mask(a["shape"], a["coords"]), _mask(b["shape"], b["coords"])
    inter = float(np.logical_and(ma, mb).sum())
    sa, sb = float(ma.sum()), float(mb.sum())
    union = sa + sb - inter
    return (inter / union if union else 0.0), (2 * inter / (sa + sb) if sa + sb else 0.0)


def levenshtein(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, truth: str) -> float:
    pred, truth = pred.lower().strip(), truth.lower().strip()
    return levenshtein(pred, truth) / max(1, len(truth))


def wer(pred: str, truth: str) -> float:
    p, t = pred.lower().split(), truth.lower().split()
    return levenshtein(p, t) / max(1, len(t))


def average_precision(scored: list[tuple[float, bool]], n_truth: int) -> float:
    """All-point interpolated AP (VOC 2010+) from (confidence, is_tp) pairs."""
    if n_truth == 0:
        return 0.0
    scored = sorted(scored, key=lambda s: -s[0])
    tp = fp = 0
    precisions, recalls = [], []
    for _, hit in scored:
        tp += hit
        fp += not hit
        precisions.append(tp / (tp + fp))
        recalls.append(tp / n_truth)
    ap, prev_r = 0.0, 0.0
    for i, r in enumerate(recalls):
        ap += (r - prev_r) * max(precisions[i:])
        prev_r = r
    return ap


def match(preds: list[dict], truths: list[dict], iou_threshold: float = 0.5):
    """Greedy one-to-one matching by IoU within the same category."""
    pairs, used = [], set()
    for p in sorted(preds, key=lambda a: -(a["confidence"] or 0)):
        best, best_iou = None, iou_threshold
        for i, t in enumerate(truths):
            if i in used or t["category"] != p["category"]:
                continue
            iou = box_iou(bbox_of(p["shape"], p["coords"]), bbox_of(t["shape"], t["coords"]))
            if iou >= best_iou:
                best, best_iou = i, iou
        if best is not None:
            used.add(best)
            pairs.append((p, truths[best], best_iou))
        else:
            pairs.append((p, None, 0.0))
    missed = [t for i, t in enumerate(truths) if i not in used]
    return pairs, missed


def evaluate(store: AnnotationStore, dataset_id: int | None = None, iou_threshold: float = 0.5) -> dict:
    brands = {b["id"]: b["name"] for b in store.brands.all()}
    per_cat = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "scored": [], "ious": []})
    brand_pairs, ocr_pairs, seg_pairs = [], [], []
    images_used = 0
    for image in store.images(dataset_id):
        anns = store.annotations(image["id"])
        if not anns or any(a["status"] == "pending" for a in anns):
            continue
        preds = [a for a in anns if a["source"] == "ai"]
        truths = [a for a in anns if a["status"] == "approved"]
        if not preds and not truths:
            continue
        images_used += 1
        pairs, missed = match(preds, truths, iou_threshold)
        for p, t, iou in pairs:
            stats = per_cat[p["category"]]
            hit = t is not None
            stats["tp" if hit else "fp"] += 1
            stats["scored"].append((p["confidence"] or 0.0, hit))
            if hit:
                stats["ious"].append(iou)
                if p["category"] in ("brand_name", "brand_symbol"):
                    brand_pairs.append((t["brand_id"], p["brand_id"]))
                if p["category"] == "brand_name" and p["text"] and t["brand_id"] in brands:
                    ocr_pairs.append((p["text"], brands[t["brand_id"]]))
                if "polygon" in (p["shape"], t["shape"]):
                    seg_pairs.append(mask_iou_dice(p, t))
        for t in missed:
            per_cat[t["category"]]["fn"] += 1

    detection = {}
    for cat, s in per_cat.items():
        precision = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        recall = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        detection[cat] = {"tp": s["tp"], "fp": s["fp"], "fn": s["fn"], "precision": precision,
                          "recall": recall, "f1": f1,
                          "ap50": average_precision(s["scored"], s["tp"] + s["fn"]),
                          "mean_iou": float(np.mean(s["ious"])) if s["ious"] else 0.0}
    map50 = float(np.mean([d["ap50"] for d in detection.values()])) if detection else 0.0

    labels = sorted({b for pair in brand_pairs for b in pair}, key=lambda x: (x is None, x or 0))
    confusion = {brands.get(t, "Unknown"): Counter(brands.get(p, "Unknown") for tt, p in brand_pairs if tt == t)
                 for t in labels}
    correct = sum(1 for t, p in brand_pairs if t == p and t is not None)
    per_brand = {}
    for b in labels:
        tp = sum(1 for t, p in brand_pairs if t == b and p == b)
        fp = sum(1 for t, p in brand_pairs if p == b and t != b)
        fn = sum(1 for t, p in brand_pairs if t == b and p != b)
        per_brand[brands.get(b, "Unknown")] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}
    return {
        "images_evaluated": images_used,
        "iou_threshold": iou_threshold,
        "detection": detection,
        "map50": map50,
        "classification": {"pairs": len(brand_pairs),
                           "accuracy": correct / len(brand_pairs) if brand_pairs else 0.0,
                           "per_brand": per_brand,
                           "confusion": {k: dict(v) for k, v in confusion.items()}},
        "ocr": {"pairs": len(ocr_pairs),
                "cer": float(np.mean([cer(p, t) for p, t in ocr_pairs])) if ocr_pairs else None,
                "wer": float(np.mean([wer(p, t) for p, t in ocr_pairs])) if ocr_pairs else None,
                "brand_identification_rate": (sum(1 for t, p in brand_pairs if t == p) / len(brand_pairs))
                if brand_pairs else None},
        "segmentation": {"pairs": len(seg_pairs),
                         "mask_iou": float(np.mean([s[0] for s in seg_pairs])) if seg_pairs else None,
                         "dice": float(np.mean([s[1] for s in seg_pairs])) if seg_pairs else None},
    }
