"""Accuracy of a prediction CSV (e.g. all_model_predictions.csv from test.py).

Ground truth: a verified column (Ground_Truth / Actual_Brand / True_Brand) when
it holds real brand names. When the 'true' column is generic (every row says
'images', as in the test.py output) the brand is taken from the brand folder
(the last part of Folder, e.g. 'images\\Rico Bay' -> 'Rico Bay'). That label
is only as reliable as the folder sorting, so it is reported as
'folder name' ground truth.

One image can have several prediction rows; the highest-confidence one counts.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

NO_DETECTION = {"no detection", "none", "nan", ""}


def norm(text) -> str:
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _column(header: list[str], *candidates: str) -> Optional[str]:
    lowered = {h.strip().lower(): h for h in header}
    for c in candidates:
        if c.lower() in lowered:
            return lowered[c.lower()]
    return None


def evaluate_csv(csv_path: str | Path, model_classes: Optional[Iterable[str]] = None) -> dict:
    with open(csv_path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = reader.fieldnames or []
    if not rows:
        raise ValueError("The CSV has no rows.")
    image_col = _column(header, "Image", "Image_Name", "Filename", "File")
    folder_col = _column(header, "Folder", "Image_Folder", "Directory")
    truth_col = _column(header, "Ground_Truth", "Actual_Brand", "True_Brand", "True_Bottle", "Brand_Name", "Brand")
    pred_col = _column(header, "Predicted_Bottle", "Predicted_Brand", "Predicted", "Prediction")
    conf_col = _column(header, "Confidence", "Score")
    if not pred_col:
        raise ValueError("The CSV needs a prediction column (Predicted_Bottle / Predicted_Brand).")

    truth_values = {norm(r.get(truth_col, "")) for r in rows} if truth_col else set()
    generic_truth = (not truth_col) or len(truth_values) <= 1
    source = f"column '{truth_col}'" if not generic_truth else "folder name (brand folder of each image)"

    def truth_of(r):
        if not generic_truth:
            return str(r[truth_col]).strip()
        if folder_col and r.get(folder_col):
            return re.split(r"[\\/]+", str(r[folder_col]).strip())[-1]
        image = str(r.get(image_col, ""))
        return image.split("__")[0] if "__" in image else ""

    best = {}
    for index, r in enumerate(rows):
        key = (r.get(folder_col, "") if folder_col else "") + "|" + str(r.get(image_col, index))
        try:
            conf = float(r.get(conf_col) or 0) if conf_col else 0.0
        except ValueError:
            conf = 0.0
        pred = str(r.get(pred_col, "")).strip()
        if norm(pred) in NO_DETECTION:
            pred, conf = "NO DETECTION", 0.0
        if key not in best or conf > best[key]["confidence"]:
            best[key] = {"image": r.get(image_col, ""), "truth": truth_of(r), "prediction": pred,
                         "confidence": conf}

    classes = {norm(c) for c in model_classes} if model_classes else None
    per_brand = defaultdict(lambda: {"images": 0, "detected": 0, "correct": 0, "wrong": defaultdict(int)})
    results = []
    for item in best.values():
        detected = item["prediction"] != "NO DETECTION"
        correct = detected and norm(item["truth"]) == norm(item["prediction"])
        in_model = None if classes is None else norm(item["truth"]) in classes
        item.update(detected=detected, correct=correct, in_model=in_model)
        results.append(item)
        b = per_brand[item["truth"]]
        b["images"] += 1
        b["detected"] += detected
        b["correct"] += correct
        if detected and not correct:
            b["wrong"][item["prediction"]] += 1

    def summary(items):
        n = len(items)
        det = sum(i["detected"] for i in items)
        cor = sum(i["correct"] for i in items)
        return {"images": n, "detected": det, "correct": cor,
                "wrong_brand": det - cor, "no_detection": n - det,
                "accuracy": cor / n if n else 0.0,
                "detection_rate": det / n if n else 0.0,
                "precision_on_detected": cor / det if det else 0.0}

    report = {"ground_truth_source": source, "rows": len(rows), "overall": summary(results),
              "brands": len(per_brand), "results": results}
    if classes is not None:
        known = [i for i in results if i["in_model"]]
        unknown = [i for i in results if not i["in_model"]]
        report["trained_brands"] = summary(known)
        report["untrained_brands"] = summary(unknown)
        report["trained_brand_count"] = len({i["truth"] for i in known})
        report["untrained_brand_count"] = len({i["truth"] for i in unknown})
    report["per_brand"] = [
        {"brand": brand, "in_model": (None if classes is None else norm(brand) in classes),
         "images": b["images"], "detected": b["detected"], "correct": b["correct"],
         "accuracy": b["correct"] / b["images"] if b["images"] else 0.0,
         "most_confused_with": max(b["wrong"], key=b["wrong"].get) if b["wrong"] else ""}
        for brand, b in sorted(per_brand.items())]
    return report


def write_report(report: dict, out_path: str | Path) -> Path:
    out = Path(out_path)
    with open(out, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Brand", "In model classes", "Images", "Detected", "Correct", "Accuracy", "Most confused with"])
        for b in report["per_brand"]:
            writer.writerow([b["brand"], "" if b["in_model"] is None else ("Yes" if b["in_model"] else "No"),
                             b["images"], b["detected"], b["correct"], f"{b['accuracy']:.1%}", b["most_confused_with"]])
    return out
