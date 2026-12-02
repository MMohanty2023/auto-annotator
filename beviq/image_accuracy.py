"""Image Accuracy: run a detection model on images and compare with ground truth.

Ground truth per image
* brand  : from the brand folder, the file-name prefix ('Brand__file.jpg'), or the
           label class (classes.txt); 'auto' picks label > filename > folder.
* boxes  : YOLO .txt label next to the image (or in a labels folder). Without a
           label file only brand recognition is evaluated (no box metrics).

Per image
* recognition : top prediction's brand (and Brand ID) == true brand
* detection   : predictions matched to ground-truth boxes (same brand, IoU >= t)
                -> TP / FP / FN, IoU of matched boxes
* special     : brand recognised but box in the wrong place; object found but
                wrong brand; missed; false detection on a brand the model lacks.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from beviq.core.image_io import IMAGE_EXTENSIONS, read_image

STATUSES = ["Correct", "Partially correct", "Brand correct, location wrong", "Wrong brand (object found)",
            "Wrong brand", "Missed (no detection)", "False detection (brand not in model)",
            "Correct rejection (brand not in model)", "No ground truth"]


def norm(text) -> str:
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Options:
    iou_threshold: float = 0.5
    confidence: float = 0.25
    brand_source: str = "auto"          # auto | folder | filename | label
    labels_dir: str = ""                # optional separate folder with .txt labels
    classes_file: str = ""              # optional classes.txt for label class IDs


# ---------------------------------------------------------------- truth
def read_classes(root: Path, classes_file: str = "") -> list[str]:
    for candidate in ([Path(classes_file)] if classes_file else []) + [root / "classes.txt"]:
        if candidate.is_file():
            return [l.strip() for l in candidate.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    return []


def ground_truth(image_path: Path, root: Path, width: int, height: int, options: Options,
                 classes: list[str]) -> dict:
    folder_brand = image_path.parent.name if image_path.parent != root else ""
    file_brand = image_path.name.split("__")[0] if "__" in image_path.name else ""
    label = (Path(options.labels_dir) / f"{image_path.stem}.txt") if options.labels_dir else image_path.with_suffix(".txt")
    boxes = []
    has_label = label.is_file()
    if has_label:
        for parts in (l.split() for l in label.read_text(encoding="utf-8", errors="ignore").splitlines()):
            try:
                cls, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
            except (ValueError, IndexError):
                continue
            boxes.append({"label_class": cls,
                          "box": [(xc - w / 2) * width, (yc - h / 2) * height,
                                  (xc + w / 2) * width, (yc + h / 2) * height]})
    label_brand = ""
    if boxes and classes and all(0 <= b["label_class"] < len(classes) for b in boxes):
        label_brand = classes[max(set(b["label_class"] for b in boxes),
                                  key=[b["label_class"] for b in boxes].count)]
    source = options.brand_source
    if source == "auto":
        brand = label_brand or file_brand or folder_brand
        source = "label" if label_brand else "filename" if file_brand else "folder"
    else:
        brand = {"label": label_brand, "filename": file_brand, "folder": folder_brand}.get(source, "")
    for b in boxes:   # brand of each GT box: its label class when classes.txt maps it, else the image brand
        b["brand"] = classes[b["label_class"]] if (source == "label" and classes
                                                    and 0 <= b["label_class"] < len(classes)) else brand
    return {"brand": brand, "brand_source": source, "boxes": boxes, "has_label": has_label}


# ------------------------------------------------------------- matching
def evaluate_image(preds: list[dict], truth: dict, iou_threshold: float, model_brands: set[str]) -> dict:
    """preds: [{'class', 'class_id', 'confidence', 'box'}] sorted by confidence (desc)."""
    brand = truth["brand"]
    in_model = norm(brand) in model_brands if brand else None
    top = preds[0] if preds else None
    recognition = bool(top and brand and norm(top["class"]) == norm(brand))
    out = {"true_brand": brand, "in_model": in_model, "top": top, "recognition_correct": recognition,
           "tp": [], "fp": [], "fn": [], "has_boxes": bool(truth["boxes"]),
           "best_iou_any_class": 0.0, "located_wrong_brand": False}
    gts = truth["boxes"]
    if gts:
        used = set()
        for p in preds:
            best, best_iou = None, iou_threshold
            for i, g in enumerate(gts):
                if i in used or norm(g["brand"]) != norm(p["class"]):
                    continue
                v = iou(p["box"], g["box"])
                if v >= best_iou:
                    best, best_iou = i, v
            if best is None:
                out["fp"].append(p)
            else:
                used.add(best)
                out["tp"].append({**p, "iou": best_iou})
        out["fn"] = [g for i, g in enumerate(gts) if i not in used]
        any_iou = [iou(p["box"], g["box"]) for p in preds for g in gts]
        out["best_iou_any_class"] = max(any_iou) if any_iou else 0.0
        out["located_wrong_brand"] = any(iou(p["box"], g["box"]) >= iou_threshold and norm(p["class"]) != norm(g["brand"])
                                         for p in preds for g in gts)
    out["status"] = _status(out, preds)
    return out


def _status(r, preds) -> str:
    if not r["true_brand"]:
        return "No ground truth"
    if r["in_model"] is False:
        return "False detection (brand not in model)" if preds else "Correct rejection (brand not in model)"
    if not preds:
        return "Missed (no detection)"
    if r["has_boxes"]:
        if r["tp"] and not r["fp"] and not r["fn"]:
            return "Correct"
        if r["tp"]:
            return "Partially correct"
        if r["recognition_correct"]:
            return "Brand correct, location wrong"
        if r["located_wrong_brand"]:
            return "Wrong brand (object found)"
        return "Wrong brand"
    return "Correct" if r["recognition_correct"] else "Wrong brand"


# ------------------------------------------------------------- dataset
def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                  and not any(part.startswith((".", "_")) for part in p.relative_to(root).parts))


def run(model_path: str, root: str | Path, options: Options,
        progress: Callable[[int, int, str], None] = lambda *a: None,
        should_stop: Callable[[], bool] = lambda: False, images: Optional[list[Path]] = None) -> dict:
    from beviq.ai.models import class_names, load_yolo
    root = Path(root)
    model = load_yolo(model_path)
    names = class_names(model)
    name_to_id = {norm(n): int(i) for i, n in names.items()}
    model_brands = set(name_to_id)
    classes = read_classes(root, options.classes_file)
    images = images if images is not None else list_images(root)
    results = []
    for index, path in enumerate(images, 1):
        if should_stop():
            break
        img = read_image(path)
        if img is None:
            results.append({"image": str(path), "status": "No ground truth", "error": "cannot read image",
                            "preds": [], "truth": {"brand": "", "boxes": []}})
            continue
        h, w = img.shape[:2]
        res = model.predict(img, conf=options.confidence, verbose=False)[0]
        preds = [{"class": str(names.get(int(b.cls[0]), b.cls[0])), "class_id": int(b.cls[0]),
                  "confidence": float(b.conf[0]), "box": [float(v) for v in b.xyxy[0].tolist()]}
                 for b in (res.boxes or [])]
        preds.sort(key=lambda p: -p["confidence"])
        truth = ground_truth(path, root, w, h, options, classes)
        r = evaluate_image(preds, truth, options.iou_threshold, model_brands)
        r.update(image=str(path), preds=preds, truth=truth, error="",
                 true_brand_id=name_to_id.get(norm(truth["brand"])),
                 brand_id_correct=bool(preds and name_to_id.get(norm(truth["brand"])) == preds[0]["class_id"]))
        results.append(r)
        progress(index, len(images), path.name)
    return summarize(results, options, names)


def summarize(results: list[dict], options: Options, names: dict | None = None) -> dict:
    evaluated = [r for r in results if r.get("true_brand")]
    trained = [r for r in evaluated if r.get("in_model")]
    tp = sum(len(r["tp"]) for r in trained)
    fp = sum(len(r["fp"]) for r in trained if r["has_boxes"])
    fn = sum(len(r["fn"]) for r in trained)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ious = [t["iou"] for r in trained for t in r["tp"]]
    loc = [r["best_iou_any_class"] for r in trained if r["has_boxes"] and r["preds"]]
    all_conf = [p["confidence"] for r in results for p in r.get("preds", [])]
    tp_conf = [t["confidence"] for r in trained for t in r["tp"]] +         [r["top"]["confidence"] for r in evaluated if not r["has_boxes"] and r["recognition_correct"]]
    has_box_data = tp + fp + fn > 0
    fp_conf = [p["confidence"] for r in evaluated for p in (r["fp"] if r["has_boxes"] else
                                                             ([] if r["recognition_correct"] else r["preds"]))]
    counts = defaultdict(int)
    for r in results:
        counts[r["status"]] += 1
    per_brand = defaultdict(lambda: {"images": 0, "recognised": 0, "tp": 0, "fp": 0, "fn": 0, "missed": 0,
                                     "in_model": None, "confused": defaultdict(int)})
    for r in evaluated:
        b = per_brand[r["true_brand"]]
        b["images"] += 1
        b["in_model"] = r["in_model"]
        b["recognised"] += r["recognition_correct"]
        b["tp"] += len(r["tp"])
        b["fp"] += len(r["fp"])
        b["fn"] += len(r["fn"])
        b["missed"] += not r["preds"]
        if r["preds"] and not r["recognition_correct"]:
            b["confused"][r["preds"][0]["class"]] += 1
    n_trained = len(trained)
    untrained = [r for r in evaluated if r.get("in_model") is False]
    return {
        "options": options.__dict__,
        "images": len(results),
        "evaluated": len(evaluated),
        "with_boxes": sum(1 for r in evaluated if r["has_boxes"]),
        "trained_images": n_trained,
        "untrained_images": len(untrained),
        "recognition_accuracy": (sum(r["recognition_correct"] for r in trained) / n_trained) if n_trained else 0.0,
        "brand_id_accuracy": (sum(r.get("brand_id_correct", False) for r in trained) / n_trained) if n_trained else 0.0,
        "overall_recognition_accuracy": (sum(r["recognition_correct"] for r in evaluated) / len(evaluated)) if evaluated else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "detection_precision": precision if has_box_data else None,
        "detection_recall": recall if has_box_data else None,
        "f1": f1 if has_box_data else None,
        "detection_accuracy": tp / (tp + fp + fn) if has_box_data else None,
        "mean_iou": sum(ious) / len(ious) if ious else None,
        "mean_localization_iou": sum(loc) / len(loc) if loc else 0.0,
        "correct_predictions": sum(1 for r in evaluated if r["recognition_correct"]),
        "incorrect_predictions": sum(1 for r in evaluated if r["preds"] and not r["recognition_correct"]),
        "missed_detections": sum(1 for r in trained if not r["preds"]) + fn,
        "false_detections_untrained": sum(1 for r in untrained if r["preds"]),
        "brand_correct_location_wrong": counts.get("Brand correct, location wrong", 0),
        "average_confidence": sum(all_conf) / len(all_conf) if all_conf else 0.0,
        "average_confidence_correct": sum(tp_conf) / len(tp_conf) if tp_conf else None,
        "average_confidence_wrong": sum(fp_conf) / len(fp_conf) if fp_conf else None,
        "status_counts": dict(counts),
        "per_brand": [{"brand": k, "in_model": v["in_model"], "images": v["images"], "recognised": v["recognised"],
                       "recognition_accuracy": v["recognised"] / v["images"], "tp": v["tp"], "fp": v["fp"],
                       "fn": v["fn"], "missed": v["missed"],
                       "most_confused_with": max(v["confused"], key=v["confused"].get) if v["confused"] else ""}
                      for k, v in sorted(per_brand.items())],
        "results": results,
    }


def export_csv(report: dict, path: str | Path) -> Path:
    import csv
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        w = csv.writer(handle)
        w.writerow(["Image", "True brand", "True brand ID", "In model", "Top prediction", "Predicted ID", "Confidence",
                    "Brand correct", "Brand ID correct", "GT boxes", "TP", "FP", "FN (missed)", "Best IoU",
                    "Matched IoU", "Status"])
        for r in report["results"]:
            top = r.get("top") or {}
            w.writerow([r["image"], r.get("true_brand", ""), r.get("true_brand_id", ""), r.get("in_model", ""),
                        top.get("class", "NO DETECTION"), top.get("class_id", ""),
                        f"{top['confidence']:.4f}" if top else "", r.get("recognition_correct", ""),
                        r.get("brand_id_correct", ""), len(r.get("truth", {}).get("boxes", [])),
                        len(r.get("tp", [])), len(r.get("fp", [])), len(r.get("fn", [])),
                        f"{r.get('best_iou_any_class', 0):.3f}",
                        ";".join(f"{t['iou']:.3f}" for t in r.get("tp", [])), r["status"]])
    return path
