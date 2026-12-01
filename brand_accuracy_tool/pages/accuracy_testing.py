"""Accuracy Testing Engine page."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import get_output_base_dir
from core.accuracy_metrics import evaluate_predictions
from core.prediction_engine import run_accuracy_test_batch
from core.report_generator import create_session_output_structure, generate_full_reports


def render() -> None:
    st.header("🎯 Accuracy Testing Engine")

    adapter = st.session_state["model_adapter"]
    if not getattr(adapter, "connected", False):
        st.error("MODEL NOT CONNECTED. Go to **Model Configuration** and connect your model first.")
        return

    records = st.session_state.get("matched_records") or st.session_state.get("selected_records", [])
    if not records:
        st.warning("No images selected. Go to **Dataset Upload** (and optionally **Excel/CSV Mapping**) first.")
        return

    # Ensure GT fields exist even if Excel mapping was skipped
    prepared = []
    for r in records:
        item = dict(r)
        if "gt_status" not in item:
            item.update({
                "actual_brand": "",
                "actual_brand_id": "",
                "actual_category": "",
                "actual_logo": "",
                "actual_symbol": "",
                "supplier_name": "",
                "gt_status": "GROUND TRUTH MISSING",
                "gt_verified": False,
            })
        prepared.append(item)

    cfg = st.session_state["config"]
    st.info(
        f"Ready to evaluate **{len(prepared)}** images using **{adapter.backend_name}** "
        f"(Version: `{cfg['model_config'].get('model_version', 'v1.0')}`)."
    )

    col1, col2 = st.columns(2)
    auto_export = col1.checkbox("Automatically save full Desktop reports after testing", value=True)
    save_copies = col2.checkbox("Save categorized annotated image copies", value=True)

    c_run, c_cancel = st.columns([2, 1])
    if c_cancel.button("🛑 Cancel Run"):
        st.session_state["cancel_testing"] = True

    if c_run.button("▶️ Run Accuracy Test", type="primary"):
        st.session_state["cancel_testing"] = False
        prog = st.progress(0, text="Starting accuracy testing...")

        def on_progress(idx: int, total: int, name: str):
            prog.progress(idx / max(1, total), text=f"Evaluating {idx}/{total}: {name}")

        results = run_accuracy_test_batch(
            prepared,
            adapter,
            model_version=cfg["model_config"].get("model_version", "v1.0"),
            progress_cb=on_progress,
            cancel_check=lambda: st.session_state.get("cancel_testing", False),
        )

        metrics = evaluate_predictions(
            results,
            high_thresh=float(cfg.get("confidence_high", 0.90)),
            med_thresh=float(cfg.get("confidence_medium", 0.70)),
            normalize_brands=bool(cfg.get("auto_normalize_brands", True)),
        )

        ds = st.session_state.get("dataset_summary", {})
        session_meta = {
            "session_uid": datetime.now().strftime("Session_%Y%m%d_%H%M%S"),
            "dataset_name": ds.get("dataset_name", "Dataset"),
            "dataset_path": ds.get("root_dir", ""),
            "model_name": Path(cfg["model_config"].get("model_path", "")).name or adapter.backend_name,
            "model_version": cfg["model_config"].get("model_version", "v1.0"),
            "model_backend": adapter.backend_name,
            "testing_date": datetime.now().isoformat(timespec="seconds"),
            "status": "cancelled" if st.session_state.get("cancel_testing") else "completed",
            "total_images": metrics["total_images"],
            "verified_images": metrics["verified_images"],
            "correct_predictions": metrics["correct_predictions"],
            "incorrect_predictions": metrics["incorrect_predictions"],
            "missing_gt_count": metrics["missing_gt_count"],
            "overall_accuracy": metrics["overall_accuracy"],
            "avg_confidence": metrics["avg_confidence"],
            "config": cfg["model_config"],
            "metrics": metrics,
            "output_dir": "",
        }

        if auto_export:
            dirs = create_session_output_structure(get_output_base_dir(cfg), session_meta["session_uid"])
            report_paths = generate_full_reports(
                dirs,
                session_meta,
                results,
                metrics,
                auto_annotations=st.session_state.get("auto_annotations"),
                manual_annotations=st.session_state["db"].list_manual_annotations(),
                quality_rows=st.session_state.get("quality_rows"),
                high_thresh=float(cfg.get("confidence_high", 0.90)),
                med_thresh=float(cfg.get("confidence_medium", 0.70)),
                save_image_copies=save_copies,
            )
            session_meta["output_dir"] = report_paths["session_dir"]
            st.session_state["last_report_paths"] = report_paths

        db = st.session_state["db"]
        sid = db.create_session(session_meta)
        db.save_predictions(sid, results)

        st.session_state["prediction_rows"] = results
        st.session_state["metrics"] = metrics
        st.session_state["current_session_meta"] = session_meta
        prog.progress(1.0, text="Completed!")
        st.success(
            f"Testing complete! Official Accuracy (on {metrics['verified_images']} verified images): "
            f"**{metrics['overall_accuracy']:.2f}%** ({metrics['correct_predictions']} correct / {metrics['incorrect_predictions']} incorrect)"
        )

    preds = st.session_state.get("prediction_rows", [])
    if preds:
        st.subheader("Latest Prediction Results")
        df = pd.DataFrame([
            {
                "Image": r.get("image_name"),
                "Folder": r.get("folder_name"),
                "Actual Brand": r.get("actual_brand") or r.get("gt_status"),
                "Predicted Brand": r.get("predicted_brand"),
                "Correct": r.get("is_correct"),
                "Confidence": r.get("confidence"),
                "Time (ms)": round(float(r.get("processing_time_ms") or 0), 2),
                "GT Status": r.get("gt_status"),
            }
            for r in preds
        ])
        st.dataframe(df, use_container_width=True)
