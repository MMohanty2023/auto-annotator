"""
Core engine for AI IMAGE DETECTION & ACCURACY TESTING.

Workflow:
  UPLOAD IMAGE -> AI DETECTION -> BRAND PREDICTION -> CONFIDENCE SCORE
  -> GROUND TRUTH VERIFICATION -> CORRECT/INCORRECT RESULT -> ACCURACY REPORT

Strict rules enforced here:
  * Predictions come only from the connected model adapter (no dummy output).
  * A prediction is never treated as Ground Truth.
  * Without verified Ground Truth an image is never CORRECT; it is
    GROUND TRUTH MISSING or NEEDS MANUAL VERIFICATION and excluded from accuracy.
  * Model confidence and verified accuracy are reported separately.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import random
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from config.settings import LOGS_DIR, OUTPUTS_DIR, SUPPORTED_IMAGE_EXTENSIONS
from core.accuracy_metrics import compare_brand_labels, evaluate_predictions, normalize_brand_name

# ----------------------------------------------------------------- statuses
CORRECT = "CORRECT"
INCORRECT = "INCORRECT"
GT_MISSING = "GROUND TRUTH MISSING"
NEEDS_REVIEW = "NEEDS MANUAL VERIFICATION"
MODEL_NOT_CONNECTED = "MODEL NOT CONNECTED"
PREDICTION_FAILED = "PREDICTION FAILED"
ALL_STATUSES = [CORRECT, INCORRECT, NEEDS_REVIEW, GT_MISSING, PREDICTION_FAILED, MODEL_NOT_CONNECTED]

# Reserved status palette (always shown with icon + label, never colour alone).
STATUS_STYLE = {
    CORRECT: {"color": "#0aac23", "icon": "✅", "label": "Correct"},
    INCORRECT: {"color": "#dc3c3d", "icon": "❌", "label": "Incorrect"},
    NEEDS_REVIEW: {"color": "#fbb315", "icon": "⚠️", "label": "Needs review"},
    GT_MISSING: {"color": "#8a8a8a", "icon": "➖", "label": "Ground truth missing"},
    PREDICTION_FAILED: {"color": "#f18a59", "icon": "⛔", "label": "Prediction failed"},
    MODEL_NOT_CONNECTED: {"color": "#5c5c5c", "icon": "🔌", "label": "Model not connected"},
}

UPLOAD_DIR = OUTPUTS_DIR / "detection_uploads"


def get_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("image_detection")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / "image_detection.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger


# ------------------------------------------------------------------ inputs
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_supported_image(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(name).name)[:150] or "image"


def store_uploaded_image(name: str, data: bytes, upload_dir: Path = UPLOAD_DIR) -> Dict[str, Any]:
    """
    Save an uploaded image's original bytes (unchanged) into the local upload store.
    The stored file is a byte-identical copy; nothing is re-encoded or overwritten.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256_bytes(data)
    dest = upload_dir / f"{digest[:16]}_{_safe_name(name)}"
    if not dest.exists():
        dest.write_bytes(data)
    rel_parts = Path(name.replace("\\", "/")).parts
    return {
        "image_name": Path(name).name,
        "image_path": str(dest),
        "source_path": name,
        "relative_folder": "/".join(rel_parts[:-1]),
        "image_hash": digest,
    }


def scan_local_folder(folder: str | Path) -> List[Dict[str, Any]]:
    """Recursively list supported images in a local folder. Images are read in place, never modified."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    items = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if is_supported_image(fn):
                p = Path(dirpath) / fn
                rel = p.relative_to(root)
                items.append({
                    "image_name": fn,
                    "image_path": str(p),
                    "source_path": str(p),
                    "relative_folder": "/".join(rel.parts[:-1]),
                    "image_hash": "",  # computed lazily at run time
                })
    items.sort(key=lambda x: x["image_path"].lower())
    return items


def select_batch(items: List[Dict[str, Any]], count: Optional[int], mode: str = "first", seed: int = 42) -> List[Dict[str, Any]]:
    """Pick the first N, a reproducible random N, or all images."""
    if not count or count >= len(items):
        return list(items)
    if mode == "random":
        rng = random.Random(seed)
        return sorted(rng.sample(items, count), key=lambda x: x["image_path"].lower())
    return list(items[:count])


# ----------------------------------------------------------- ground truth
def suggest_label_from_name(image_name: str, relative_folder: str = "") -> str:
    """
    Candidate label from the dataset naming convention ('Brand__file.jpg') or the image's
    brand sub-folder. This is ONLY a suggestion: it is never treated as verified Ground Truth
    until a person confirms it.
    """
    stem = Path(image_name).name
    if "__" in stem:
        cand = stem.split("__", 1)[0].strip()
        if cand:
            return cand
    parts = [p for p in (relative_folder or "").replace("\\", "/").split("/") if p]
    if parts and parts[-1].lower() not in {"images", "image", "img", "imgs", "uploads"}:
        return parts[-1]
    return ""


class SheetGroundTruth:
    """
    Verified Excel/CSV Ground Truth, matched to images by exact path, exact filename or
    exact filename stem only. (No fuzzy or folder-based guessing: an approximate match is
    not image-level Ground Truth.)
    """

    def __init__(self, df: Optional[pd.DataFrame], mapping: Dict[str, Optional[str]], source_name: str = "Excel/CSV"):
        self.source_name = source_name
        self.by_path: Dict[str, Dict[str, str]] = {}
        self.by_name: Dict[str, Dict[str, str]] = {}
        self.by_stem: Dict[str, Dict[str, str]] = {}
        self.rows = 0
        if df is None or df.empty or not mapping.get("brand_name"):
            return

        def val(row, field):
            col = mapping.get(field)
            if not col or col not in row:
                return ""
            v = row[col]
            return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()

        for _, row in df.iterrows():
            rec = {f: val(row, f) for f in ("image_name", "image_path", "brand_name", "brand_id",
                                             "category", "product_name", "correct_annotation")}
            if not rec["brand_name"]:
                continue
            self.rows += 1
            if rec["image_path"]:
                self.by_path[os.path.normcase(rec["image_path"])] = rec
                self.by_name.setdefault(Path(rec["image_path"]).name.lower(), rec)
            if rec["image_name"]:
                self.by_name[Path(rec["image_name"]).name.lower()] = rec
                self.by_stem.setdefault(Path(rec["image_name"]).stem.lower(), rec)

    def lookup(self, image_name: str, source_path: str = "") -> Optional[Dict[str, str]]:
        if source_path:
            hit = self.by_path.get(os.path.normcase(source_path))
            if hit:
                return hit
        return self.by_name.get(image_name.lower()) or self.by_stem.get(Path(image_name).stem.lower())


def resolve_ground_truth(
    result: Dict[str, Any],
    verified_map: Dict[str, Dict[str, Any]],
    manual_map: Dict[str, Dict[str, Any]],
    sheet: Optional[SheetGroundTruth],
    use_name_suggestions: bool = True,
) -> Dict[str, Any]:
    """
    Ground Truth priority:
      1. Manually entered & confirmed GT (verified_ground_truth, by image content hash)
      2. Previously verified manual annotations (existing manual_annotations table)
      3. Verified Excel/CSV Ground Truth (exact path / filename / stem)
      4. Filename/folder suggestion -> NOT verified (needs manual verification)
    """
    h = result.get("image_hash", "")
    name = result.get("image_name", "")
    src = result.get("source_path", "") or result.get("image_path", "")

    vg = verified_map.get(h)
    if vg:
        return {"actual_brand": vg.get("brand_name", ""), "actual_brand_id": vg.get("brand_id", "") or "",
                "actual_category": vg.get("category", "") or "", "actual_product": vg.get("product_name", "") or "",
                "gt_verified": True, "gt_source": f"Verified ({vg.get('source', 'manual')})",
                "gt_verified_by": vg.get("verified_by", ""), "gt_verified_at": vg.get("verified_at", "")}

    ma = manual_map.get("path:" + str(src).lower()) or manual_map.get("path:" + str(result.get("image_path", "")).lower()) \
        or manual_map.get("name:" + name.lower())
    if ma:
        return {"actual_brand": ma.get("brand_name", ""), "actual_brand_id": ma.get("brand_id", "") or "",
                "actual_category": ma.get("category", "") or "", "actual_product": "",
                "gt_verified": True, "gt_source": "Previously verified manual annotation",
                "gt_verified_by": "", "gt_verified_at": ma.get("updated_at", "")}

    if sheet is not None:
        hit = sheet.lookup(name, src)
        if hit:
            flag = (hit.get("correct_annotation") or "").strip().lower()
            verified = flag not in {"false", "0", "no", "unverified", "n"}
            return {"actual_brand": hit.get("brand_name", ""), "actual_brand_id": hit.get("brand_id", ""),
                    "actual_category": hit.get("category", ""), "actual_product": hit.get("product_name", ""),
                    "gt_verified": verified,
                    "gt_source": f"{sheet.source_name}" + ("" if verified else " (marked unverified)"),
                    "gt_verified_by": "", "gt_verified_at": ""}

    suggestion = suggest_label_from_name(name, result.get("relative_folder", "")) if use_name_suggestions else ""
    if suggestion:
        return {"actual_brand": "", "actual_brand_id": "", "actual_category": "", "actual_product": "",
                "suggested_brand": suggestion, "gt_verified": False,
                "gt_source": "Filename/folder suggestion (unverified)", "gt_verified_by": "", "gt_verified_at": ""}

    return {"actual_brand": "", "actual_brand_id": "", "actual_category": "", "actual_product": "",
            "gt_verified": False, "gt_source": "None", "gt_verified_by": "", "gt_verified_at": ""}


def compute_status(result: Dict[str, Any], gt: Dict[str, Any]) -> str:
    """Return one of the six verification statuses. Never CORRECT without verified GT."""
    state = result.get("prediction_state", "")
    err = (result.get("error_message") or "").strip()
    if state == MODEL_NOT_CONNECTED or err.upper().startswith("MODEL NOT CONNECTED"):
        return MODEL_NOT_CONNECTED
    if state == PREDICTION_FAILED or err:
        return PREDICTION_FAILED
    has_label = bool(str(gt.get("actual_brand") or "").strip())
    if gt.get("gt_verified") and has_label:
        return CORRECT if compare_brand_labels(gt["actual_brand"], result.get("predicted_brand")) else INCORRECT
    if has_label or gt.get("suggested_brand"):
        return NEEDS_REVIEW
    return GT_MISSING


def individual_correctness(status: str) -> Optional[float]:
    """Observed correctness of ONE verified image: 100 or 0. None = NOT EVALUATED."""
    if status == CORRECT:
        return 100.0
    if status == INCORRECT:
        return 0.0
    return None


# ------------------------------------------------------------- detection run
def model_display_info(adapter) -> Dict[str, Any]:
    cfg = getattr(adapter, "config", {}) or {}
    path = cfg.get("model_path", "")
    version = cfg.get("model_version", "") or ""
    name = Path(path).name if path else getattr(adapter, "backend_name", "")
    mtime = ""
    try:
        if path and Path(path).is_file():
            mtime = datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        pass
    label = f"{name} | {version}" + (f" | modified {mtime}" if mtime else "")
    return {"model_name": name, "model_path": path, "model_version": label,
            "model_backend": getattr(adapter, "backend_name", ""),
            "confidence_threshold": cfg.get("confidence_threshold")}


def run_detection_batch(
    items: List[Dict[str, Any]],
    adapter,
    store,
    input_mode: str = "upload",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[int, Dict[str, int]]:
    """
    Run the connected model on every image. A failing image is logged, saved as
    PREDICTION FAILED and the batch continues. Returns (run_id, counts).
    """
    logger = get_logger()
    info = model_display_info(adapter)
    connected = bool(getattr(adapter, "connected", False))
    run_id = store.create_run({**info, "input_mode": input_mode, "total_images": len(items)})
    logger.info("Run %s started: %d images, model=%s, connected=%s", run_id, len(items), info["model_path"], connected)

    processed = failed = 0
    total = len(items)
    for idx, item in enumerate(items, 1):
        row: Dict[str, Any] = dict(item)
        try:
            if not row.get("image_hash"):
                row["image_hash"] = sha256_file(row["image_path"])
            try:
                from PIL import Image
                with Image.open(row["image_path"]) as im:
                    row["width"], row["height"] = im.size
            except Exception:
                row["width"] = row["height"] = None

            if not connected:
                pred = {"error": "MODEL NOT CONNECTED"}
            else:
                pred = adapter.predict(row["image_path"])
            err = pred.get("error")
            row.update({
                "predicted_brand": pred.get("predicted_brand"),
                "predicted_brand_id": pred.get("predicted_brand_id"),
                "predicted_category": pred.get("predicted_category"),
                "predicted_logo": pred.get("predicted_logo"),
                "predicted_symbol": pred.get("predicted_symbol"),
                "confidence": pred.get("confidence"),
                "top3_predictions": pred.get("top3_predictions") or [],
                "raw_detections": pred.get("raw_detections") or [],
                "processing_time_ms": pred.get("processing_time_ms"),
                "error_message": err or "",
            })
            if err and str(err).upper().startswith("MODEL NOT CONNECTED"):
                row["prediction_state"] = MODEL_NOT_CONNECTED
                failed += 1
            elif err:
                row["prediction_state"] = PREDICTION_FAILED
                failed += 1
                logger.warning("Prediction failed on %s: %s", row.get("image_name"), err)
            else:
                row["prediction_state"] = "OK"
                processed += 1
        except Exception as exc:  # unreadable file, hashing error, adapter crash ...
            logger.exception("Image failed %s: %s", row.get("image_name"), exc)
            row.update({"prediction_state": PREDICTION_FAILED, "error_message": str(exc),
                        "top3_predictions": [], "raw_detections": []})
            row.setdefault("image_hash", "")
            failed += 1
        try:
            store.save_result(run_id, row)
        except Exception as exc:
            logger.exception("Could not save result for %s: %s", row.get("image_name"), exc)
        if progress_cb:
            progress_cb(idx, total, row.get("image_name", ""))

    status = "completed" if connected else "model not connected"
    store.finish_run(run_id, processed, failed, status)
    logger.info("Run %s finished: processed=%d failed=%d", run_id, processed, failed)
    return run_id, {"total": total, "processed": processed, "failed": failed}


# ------------------------------------------------------------- evaluation
def build_evaluation_rows(
    results: List[Dict[str, Any]],
    store,
    sheet: Optional[SheetGroundTruth] = None,
    class_names: Optional[Dict[int, str]] = None,
    use_name_suggestions: bool = True,
) -> List[Dict[str, Any]]:
    """Join genuine predictions with CURRENT Ground Truth and compute per-image status."""
    verified_map = store.get_verified_gt_map(r.get("image_hash", "") for r in results)
    manual_map = store.get_manual_annotation_gt()
    name_to_id = {normalize_brand_name(v): str(k) for k, v in (class_names or {}).items()}
    rows = []
    for r in results:
        gt = resolve_ground_truth(r, verified_map, manual_map, sheet, use_name_suggestions)
        status = compute_status(r, gt)
        row = {**r, **gt}
        if not row.get("actual_brand_id") and row.get("actual_brand") and name_to_id:
            mapped = name_to_id.get(normalize_brand_name(row["actual_brand"]))
            if mapped is not None:
                row["actual_brand_id"] = mapped
                row["actual_brand_id_source"] = "model class map"
        row["status"] = status
        row["is_correct"] = True if status == CORRECT else (False if status == INCORRECT else None)
        row["individual_correctness"] = individual_correctness(status)
        # fields expected by evaluate_predictions()
        row["gt_verified"] = status in (CORRECT, INCORRECT)
        row["gt_status"] = GT_MISSING if status == GT_MISSING else ("VERIFIED" if row["gt_verified"] else status)
        rows.append(row)
    return rows


def summarize(rows: List[Dict[str, Any]], high: float = 0.90, med: float = 0.70) -> Dict[str, Any]:
    """Batch counts plus the official metrics (verified-only denominator) from evaluate_predictions."""
    scored = [r for r in rows if r["status"] in (CORRECT, INCORRECT, NEEDS_REVIEW, GT_MISSING)]
    metrics = evaluate_predictions([dict(r) for r in scored], high_thresh=high, med_thresh=med) if scored else {}
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ALL_STATUSES}
    return {
        "total": len(rows),
        "processed": len(scored),
        "failed": counts[PREDICTION_FAILED] + counts[MODEL_NOT_CONNECTED],
        "correct": counts[CORRECT],
        "incorrect": counts[INCORRECT],
        "unverified": counts[NEEDS_REVIEW] + counts[GT_MISSING],
        "needs_review": counts[NEEDS_REVIEW],
        "gt_missing": counts[GT_MISSING],
        "status_counts": counts,
        "verified": counts[CORRECT] + counts[INCORRECT],
        "verified_accuracy": (counts[CORRECT] / (counts[CORRECT] + counts[INCORRECT]) * 100.0)
        if (counts[CORRECT] + counts[INCORRECT]) else None,
        "no_detection": sum(1 for r in scored if str(r.get("predicted_brand") or "").upper() in ("", "NO DETECTION")),
        "metrics": metrics,
    }


# ------------------------------------------------------------- reporting
def _top3_text(top3: List[Dict[str, Any]]) -> str:
    return "; ".join(f"{t.get('brand')} [{t.get('brand_id')}] ({float(t.get('confidence') or 0) * 100:.1f}%)"
                     for t in (top3 or [])[:3])


def results_dataframe(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    out = []
    for r in rows:
        conf = r.get("confidence")
        detected = str(r.get("predicted_brand") or "").upper() not in ("", "NO DETECTION")
        out.append({
            "Image Name": r.get("image_name", ""),
            "Image Path": r.get("source_path") or r.get("image_path", ""),
            "Stored Copy": r.get("image_path", ""),
            "Predicted Brand": r.get("predicted_brand") or "",
            "Actual Brand": r.get("actual_brand") or "",
            "Suggested Label (unverified)": r.get("suggested_brand", "") if not r.get("actual_brand") else "",
            "Predicted Brand ID": r.get("predicted_brand_id") or "",
            "Actual Brand ID": r.get("actual_brand_id") or "",
            "Category": r.get("actual_category") or r.get("predicted_category") or "",
            "Confidence Score (%)": round(float(conf) * 100, 2) if (conf is not None and detected) else None,
            "Top 3 Predictions": _top3_text(r.get("top3_predictions")),
            "Verification Status": r.get("status", ""),
            "Correct/Incorrect": {CORRECT: "Correct", INCORRECT: "Incorrect"}.get(r.get("status"), "Not evaluated"),
            "Individual Image Correctness (%)": r.get("individual_correctness"),
            "Ground Truth Source": r.get("gt_source", ""),
            "Processing Time (ms)": round(float(r["processing_time_ms"]), 1) if r.get("processing_time_ms") is not None else None,
            "Model Version": r.get("model_version", ""),
            "Error": r.get("error_message", ""),
            "Image Hash (SHA-256)": r.get("image_hash", ""),
        })
    return pd.DataFrame(out)


def overall_dataframe(summary: Dict[str, Any], run_meta: Dict[str, Any]) -> pd.DataFrame:
    m = summary.get("metrics") or {}

    def pct(v):
        return None if v is None else round(float(v), 2)

    verified = summary["verified"]
    items = [
        ("Run", run_meta.get("run_uid", "")),
        ("Model", run_meta.get("model_version", "")),
        ("Model Path", run_meta.get("model_path", "")),
        ("Confidence Threshold", run_meta.get("confidence_threshold")),
        ("Report Generated", datetime.now().isoformat(timespec="seconds")),
        ("Total Images", summary["total"]),
        ("Successfully Processed", summary["processed"]),
        ("Failed Images", summary["failed"]),
        ("Images With No Detection", summary["no_detection"]),
        ("Verified Images (accuracy denominator)", verified),
        ("Correct Predictions", summary["correct"]),
        ("Incorrect Predictions", summary["incorrect"]),
        ("Needs Manual Verification", summary["needs_review"]),
        ("Ground Truth Missing", summary["gt_missing"]),
        ("Ground Truth Coverage (%)", pct(verified / summary["processed"] * 100) if summary["processed"] else None),
        ("Overall Verified Accuracy (%)", pct(summary["verified_accuracy"]) if verified else "NOT EVALUATED"),
        ("Top-1 Accuracy (%)", pct(m.get("top1_accuracy")) if verified else "NOT EVALUATED"),
        ("Top-3 Accuracy (%)", pct(m.get("top3_accuracy")) if verified else "NOT EVALUATED"),
        ("Precision - macro (%)", pct(m.get("precision_macro")) if verified else "NOT EVALUATED"),
        ("Recall - macro (%)", pct(m.get("recall_macro")) if verified else "NOT EVALUATED"),
        ("F1 Score - macro (%)", pct(m.get("f1_macro")) if verified else "NOT EVALUATED"),
        ("Precision - weighted (%)", pct(m.get("precision_weighted")) if verified else "NOT EVALUATED"),
        ("Recall - weighted (%)", pct(m.get("recall_weighted")) if verified else "NOT EVALUATED"),
        ("F1 Score - weighted (%)", pct(m.get("f1_weighted")) if verified else "NOT EVALUATED"),
        ("Average Model Confidence (%) - NOT accuracy", pct(m.get("avg_confidence")) if m else None),
        ("Note", "Accuracy uses only images with verified Ground Truth. Confidence is the model's self-reported "
                 "certainty and is not accuracy."),
    ]
    return pd.DataFrame(items, columns=["Metric", "Value"])


def build_report_frames(rows: List[Dict[str, Any]], summary: Dict[str, Any], run_meta: Dict[str, Any],
                        audit: Optional[List[Dict[str, Any]]] = None, low_conf: float = 0.70) -> Dict[str, pd.DataFrame]:
    df = results_dataframe(rows)
    m = summary.get("metrics") or {}
    conf_frac = df["Confidence Score (%)"] / 100.0
    frames = {
        "Image Results": df,
        "Overall Accuracy": overall_dataframe(summary, run_meta),
        "Brand-wise Accuracy": pd.DataFrame(m.get("brand_wise") or []),
        "Category-wise Accuracy": pd.DataFrame(m.get("category_wise") or []),
        "Misclassified Images": df[df["Verification Status"] == INCORRECT],
        "Unverified Images": df[df["Verification Status"].isin([NEEDS_REVIEW, GT_MISSING])],
        "Low Confidence Images": df[conf_frac.notna() & (conf_frac < low_conf)],
        "Failed Images": df[df["Verification Status"].isin([PREDICTION_FAILED, MODEL_NOT_CONNECTED])],
    }
    labels = m.get("confusion_matrix_labels") or []
    if labels and len(labels) <= 250:
        frames["Confusion Matrix"] = pd.DataFrame(m["confusion_matrix"], index=labels, columns=labels).reset_index().rename(
            columns={"index": "Actual \\ Predicted"})
    if audit is not None:
        frames["GT Audit History"] = pd.DataFrame(audit)
    for k, v in list(frames.items()):
        if v.empty:
            frames[k] = pd.DataFrame({"Info": [f"No records for '{k}'"]})
    return frames


def excel_bytes(frames: Dict[str, pd.DataFrame]) -> bytes:
    from openpyxl.styles import Font, PatternFill

    fills = {CORRECT: "C6EFCE", INCORRECT: "FFC7CE", NEEDS_REVIEW: "FFEB9C", GT_MISSING: "E7E6E6",
             PREDICTION_FAILED: "F8CBAD", MODEL_NOT_CONNECTED: "D9D9D9"}
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, frame in frames.items():
            frame.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
            for col in ws.columns:
                width = max((len(str(c.value)) if c.value is not None else 0) for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
            ws.freeze_panes = "A2"
            if "Verification Status" in frame.columns:
                ci = list(frame.columns).index("Verification Status") + 1
                for row in ws.iter_rows(min_row=2, min_col=ci, max_col=ci):
                    c = row[0]
                    if c.value in fills:
                        c.fill = PatternFill("solid", fgColor=fills[c.value])
    return buf.getvalue()


def csv_zip_bytes(frames: Dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, frame in frames.items():
            zf.writestr(re.sub(r"[^A-Za-z0-9_-]+", "_", name) + ".csv", frame.to_csv(index=False).encode("utf-8-sig"))
    return buf.getvalue()


def save_reports(frames: Dict[str, pd.DataFrame], out_dir: Path, run_uid: str) -> Dict[str, Path]:
    out_dir = Path(out_dir) / f"Detection_{run_uid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"excel": out_dir / "Detection_Accuracy_Report.xlsx", "csv": out_dir / "Image_Results.csv"}
    paths["excel"].write_bytes(excel_bytes(frames))
    frames["Image Results"].to_csv(paths["csv"], index=False, encoding="utf-8-sig")
    for name, frame in frames.items():
        if name != "Image Results":
            frame.to_csv(out_dir / (re.sub(r"[^A-Za-z0-9_-]+", "_", name) + ".csv"), index=False, encoding="utf-8-sig")
    paths["folder"] = out_dir
    return paths
