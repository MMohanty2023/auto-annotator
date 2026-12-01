"""Desktop report generator: 12-sheet Excel workbook, CSV, JSON, PDF summary, and categorized image copies."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import pandas as pd
from fpdf import FPDF
from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

from core.accuracy_metrics import classify_confidence_tier


def create_session_output_structure(base_output_dir: str | Path, session_uid: str | None = None) -> Dict[str, Path]:
    """
    Create timestamped output directory structure under Desktop/Brand_Model_Accuracy_Report
    (or user's custom output location) without overwriting originals.
    """
    base = Path(base_output_dir)
    uid = session_uid or datetime.now().strftime("Session_%Y%m%d_%H%M%S")
    session_root = base / uid
    dirs = {
        "root": session_root,
        "annotated_correct": session_root / "Annotated_Images" / "Correct",
        "annotated_incorrect": session_root / "Annotated_Images" / "Incorrect",
        "annotated_low_conf": session_root / "Annotated_Images" / "Low_Confidence",
        "annotated_unverified": session_root / "Annotated_Images" / "Unverified",
        "auto_annotation": session_root / "Annotated_Images" / "Auto_Annotation",
        "manual_annotation": session_root / "Annotated_Images" / "Manual_Annotation",
        "misclassified": session_root / "Misclassified_Images",
        "low_confidence": session_root / "Low_Confidence_Images",
        "duplicates": session_root / "Duplicate_Images",
        "poor_quality": session_root / "Poor_Quality_Images",
        "logs": session_root / "Logs",
        "history": session_root / "Testing_History",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _write_df_to_sheet(wb: Workbook, title: str, df: pd.DataFrame, highlight_col: Optional[str] = None) -> None:
    ws = wb.create_sheet(title=title[:31])
    if df is None or df.empty:
        ws.append(["No records available"])
        return

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)

    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), 1):
        ws.append(list(row))
        if r_idx == 1:
            for c_idx in range(1, len(row) + 1):
                cell = ws.cell(row=1, column=c_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"

    # Auto-fit column widths
    for col_idx, col_name in enumerate(df.columns, 1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].head(200).tolist()])
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 48)

    if highlight_col and highlight_col in df.columns:
        c_letter = get_column_letter(list(df.columns).index(highlight_col) + 1)
        rng = f"{c_letter}2:{c_letter}{len(df) + 1}"
        green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
        red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Correct"'], fill=green_fill))
        ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Incorrect"'], fill=red_fill))


def _save_annotated_copy(src_path: str, dest_path: Path, row: Dict[str, Any]) -> None:
    img = cv2.imread(src_path)
    if img is None:
        return
    bbox = row.get("bbox")
    is_corr = row.get("is_correct")
    color = (0, 200, 0) if is_corr is True else ((0, 0, 255) if is_corr is False else (255, 165, 0))
    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    pred_txt = f"Pred: {row.get('predicted_brand') or 'N/A'} ({(row.get('confidence') or 0)*100:.1f}%)"
    act_txt = f"GT: {row.get('actual_brand') or 'MISSING'}"
    cv2.putText(img, f"{pred_txt} | {act_txt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_path), img)


def generate_full_reports(
    dirs: Dict[str, Path],
    session_meta: Dict[str, Any],
    predictions: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    auto_annotations: Optional[List[Dict[str, Any]]] = None,
    manual_annotations: Optional[List[Dict[str, Any]]] = None,
    comparison_rows: Optional[List[Dict[str, Any]]] = None,
    quality_rows: Optional[List[Dict[str, Any]]] = None,
    high_thresh: float = 0.90,
    med_thresh: float = 0.70,
    save_image_copies: bool = True,
) -> Dict[str, str]:
    """Generate all Excel (12 sheets), CSV, JSON, PDF reports and categorized image copies."""
    root = dirs["root"]

    # Build Image-Level Predictions DataFrame
    pred_records = []
    for r in predictions:
        conf = r.get("confidence")
        status_str = (
            "Correct" if r.get("is_correct") is True
            else ("Incorrect" if r.get("is_correct") is False else "Unverified / Missing GT")
        )
        pred_records.append({
            "Image Name": r.get("image_name", ""),
            "Image Path": r.get("image_path", ""),
            "Folder": r.get("relative_folder") or r.get("folder_name", ""),
            "Actual Brand": r.get("actual_brand", ""),
            "Predicted Brand": r.get("predicted_brand", ""),
            "Actual Brand ID": r.get("actual_brand_id", ""),
            "Predicted Brand ID": r.get("predicted_brand_id", ""),
            "Status": status_str,
            "Confidence": round(float(conf), 4) if conf is not None else None,
            "Confidence Tier": classify_confidence_tier(conf, high_thresh, med_thresh),
            "Actual Category": r.get("actual_category", ""),
            "Predicted Category": r.get("predicted_category", ""),
            "Actual Logo": r.get("actual_logo", ""),
            "Predicted Logo": r.get("predicted_logo", ""),
            "Actual Symbol": r.get("actual_symbol", ""),
            "Predicted Symbol": r.get("predicted_symbol", ""),
            "GT Status": r.get("gt_status", ""),
            "Processing Time (ms)": round(float(r.get("processing_time_ms") or 0.0), 2),
            "Model Version": r.get("model_version", ""),
            "Annotation Status": r.get("annotation_status", ""),
        })

    df_preds = pd.DataFrame(pred_records)
    df_brand = pd.DataFrame(metrics.get("brand_wise", []))
    df_folder = pd.DataFrame(metrics.get("folder_wise", []))
    df_misclassified = df_preds[df_preds["Status"] == "Incorrect"] if not df_preds.empty else pd.DataFrame()
    df_low_conf = df_preds[df_preds["Confidence Tier"] == "Low"] if not df_preds.empty else pd.DataFrame()
    df_missing_gt = df_preds[df_preds["GT Status"] == "GROUND TRUTH MISSING"] if not df_preds.empty else pd.DataFrame()
    df_auto = pd.DataFrame(auto_annotations or [])
    df_manual = pd.DataFrame(manual_annotations or [])
    df_comp = pd.DataFrame(comparison_rows or [])
    df_qual = pd.DataFrame(quality_rows or [])

    # Confusion Matrix DataFrame
    cm_labels = metrics.get("confusion_matrix_labels", [])
    cm_data = metrics.get("confusion_matrix", [])
    if cm_labels and cm_data:
        df_cm = pd.DataFrame(cm_data, index=cm_labels, columns=cm_labels)
        df_cm.insert(0, "Actual \\ Predicted", cm_labels)
    else:
        df_cm = pd.DataFrame()

    # Summary DataFrame
    summary_rows = [
        ("Dataset Name", session_meta.get("dataset_name", "")),
        ("Dataset Path", session_meta.get("dataset_path", "")),
        ("Model Name", session_meta.get("model_name", "")),
        ("Model Version", session_meta.get("model_version", "")),
        ("Testing Date", session_meta.get("testing_date", "")),
        ("Total Images", metrics.get("total_images", 0)),
        ("Total Verified Images (Denominator)", metrics.get("verified_images", 0)),
        ("Missing Ground Truth", metrics.get("missing_gt_count", 0)),
        ("Ground Truth Coverage (%)", metrics.get("ground_truth_coverage", 0.0)),
        ("Correct Predictions", metrics.get("correct_predictions", 0)),
        ("Incorrect Predictions", metrics.get("incorrect_predictions", 0)),
        ("Overall Accuracy (%)", metrics.get("overall_accuracy", 0.0)),
        ("Top-1 Accuracy (%)", metrics.get("top1_accuracy", 0.0)),
        ("Top-3 Accuracy (%)", metrics.get("top3_accuracy") if metrics.get("top3_accuracy") is not None else "N/A"),
        ("Macro Precision (%)", metrics.get("precision_macro", 0.0)),
        ("Macro Recall (%)", metrics.get("recall_macro", 0.0)),
        ("Macro F1 (%)", metrics.get("f1_macro", 0.0)),
        ("Weighted F1 (%)", metrics.get("f1_weighted", 0.0)),
        ("Average Confidence (%)", metrics.get("avg_confidence", 0.0)),
        ("Logo Accuracy (%)", metrics.get("logo_accuracy") if metrics.get("logo_accuracy") is not None else "No Verified Logo GT"),
        ("Symbol Accuracy (%)", metrics.get("symbol_accuracy") if metrics.get("symbol_accuracy") is not None else "No Verified Symbol GT"),
    ]
    df_summary = pd.DataFrame(summary_rows, columns=["Metric", "Value"])

    # 1. Excel Report (12 sheets)
    wb = Workbook()
    wb.remove(wb.active)
    _write_df_to_sheet(wb, "Summary", df_summary)
    _write_df_to_sheet(wb, "Image-Level Predictions", df_preds, highlight_col="Status")
    _write_df_to_sheet(wb, "Brand-Wise Accuracy", df_brand)
    _write_df_to_sheet(wb, "Folder-Wise Accuracy", df_folder)
    _write_df_to_sheet(wb, "Misclassified Images", df_misclassified)
    _write_df_to_sheet(wb, "Low Confidence Images", df_low_conf)
    _write_df_to_sheet(wb, "Missing Ground Truth", df_missing_gt)
    _write_df_to_sheet(wb, "Auto Annotation Results", df_auto)
    _write_df_to_sheet(wb, "Manual Annotation Results", df_manual)
    _write_df_to_sheet(wb, "Annotation Comparison", df_comp)
    _write_df_to_sheet(wb, "Image Quality", df_qual)
    _write_df_to_sheet(wb, "Confusion Matrix", df_cm)
    excel_path = root / "Accuracy_Report.xlsx"
    wb.save(str(excel_path))

    # 2. CSV Report
    csv_path = root / "Accuracy_Report.csv"
    df_preds.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 3. Predictions.json
    json_path = root / "Predictions.json"
    json_path.write_text(json.dumps({"session": session_meta, "metrics": metrics, "predictions": predictions}, indent=2, default=str), encoding="utf-8")

    # 4. Ground_Truth.xlsx & Manual_Annotations.xlsx
    gt_path = root / "Ground_Truth.xlsx"
    gt_cols = ["Image Name", "Image Path", "Folder", "Actual Brand", "Actual Brand ID", "Actual Category", "Actual Logo", "Actual Symbol", "GT Status"]
    (df_preds[gt_cols] if not df_preds.empty else pd.DataFrame(columns=gt_cols)).to_excel(gt_path, index=False)

    manual_path = root / "Manual_Annotations.xlsx"
    df_manual.to_excel(manual_path, index=False)

    # 5. Summary_Report.pdf
    pdf_path = root / "Summary_Report.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "AI Brand Image Model Accuracy Summary Report", ln=True)
    pdf.set_font("Helvetica", size=10)
    pdf.ln(4)
    for k, v in summary_rows:
        pdf.cell(85, 7, str(k), border=1)
        pdf.cell(0, 7, str(v), border=1, ln=True)
    pdf.output(str(pdf_path))

    # 6. Categorized image copies (never touching originals)
    if save_image_copies:
        for r in predictions[:500]:  # cap bulk image copy to avoid excessive disk I/O on huge runs
            src = r.get("image_path", "")
            if not src or not Path(src).is_file():
                continue
            name = Path(src).name
            if r.get("is_correct") is True:
                _save_annotated_copy(src, dirs["annotated_correct"] / name, r)
            elif r.get("is_correct") is False:
                _save_annotated_copy(src, dirs["annotated_incorrect"] / name, r)
                shutil.copy2(src, dirs["misclassified"] / name)
            else:
                _save_annotated_copy(src, dirs["annotated_unverified"] / name, r)

            conf = r.get("confidence")
            if conf is not None and conf < med_thresh:
                _save_annotated_copy(src, dirs["annotated_low_conf"] / name, r)
                shutil.copy2(src, dirs["low_confidence"] / name)

        if quality_rows:
            for q in quality_rows[:500]:
                src = q.get("image_path", "")
                if not src or not Path(src).is_file():
                    continue
                if q.get("is_duplicate"):
                    shutil.copy2(src, dirs["duplicates"] / Path(src).name)
                if q.get("quality_category") == "Poor Quality":
                    shutil.copy2(src, dirs["poor_quality"] / Path(src).name)

    return {
        "session_dir": str(root),
        "excel": str(excel_path),
        "csv": str(csv_path),
        "json": str(json_path),
        "pdf": str(pdf_path),
        "ground_truth": str(gt_path),
        "manual_annotations": str(manual_path),
    }
