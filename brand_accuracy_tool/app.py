"""Main Streamlit entry point for the AI Brand Image Annotation & Model Accuracy Testing Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from adapters.model_adapter import create_model_adapter
from config.settings import load_config
from database.db_manager import DBManager
from pages import (
    accuracy_testing,
    annotation_comparison,
    auto_annotation,
    brand_analysis,
    dashboard,
    dataset_upload,
    excel_mapping,
    folder_analysis,
    history,
    image_detection,
    image_review,
    manual_annotation,
    model_config,
    quality_analysis,
    reports,
    settings_page,
)

st.set_page_config(
    page_title="AI Brand Image Annotation & Accuracy Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    if "config" not in st.session_state:
        st.session_state["config"] = load_config()
    if "db" not in st.session_state:
        st.session_state["db"] = DBManager()
    if "model_adapter" not in st.session_state:
        adapter = create_model_adapter(st.session_state["config"].get("model_config", {}))
        # Connect the configured model once per session so every page sees its real status.
        if adapter.backend_name != "Not Connected":
            try:
                adapter.load()
            except Exception:
                pass
        st.session_state["model_adapter"] = adapter
    defaults = {
        "scanned_records": [],
        "selected_records": [],
        "skipped_records": [],
        "dataset_summary": {},
        "gt_df": None,
        "gt_mapping": {},
        "matched_records": [],
        "prediction_rows": [],
        "metrics": {},
        "quality_rows": [],
        "auto_annotations": [],
        "reference_suggestions": [],
        "current_session_meta": {},
        "last_report_paths": {},
        "cancel_testing": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


NAV_PAGES = {
    "Dashboard": dashboard.render,
    "AI Image Detection & Accuracy": image_detection.render,
    "Dataset Upload": dataset_upload.render,
    "Excel/CSV Mapping": excel_mapping.render,
    "Model Configuration": model_config.render,
    "Accuracy Testing": accuracy_testing.render,
    "Auto Annotation": auto_annotation.render,
    "Manual Annotation": manual_annotation.render,
    "Image Review": image_review.render,
    "Brand-wise Analysis": brand_analysis.render,
    "Folder-wise Analysis": folder_analysis.render,
    "Image Quality Analysis": quality_analysis.render,
    "Annotation Comparison": annotation_comparison.render,
    "Reports & Export": reports.render,
    "Testing History": history.render,
    "Settings": settings_page.render,
}


def main() -> None:
    init_session_state()

    with st.sidebar:
        st.title("🎯 Brand AI Platform")
        st.caption("Local Annotation & Model Accuracy Suite")

        adapter = st.session_state["model_adapter"]
        if getattr(adapter, "connected", False):
            st.success(f"Model: {adapter.backend_name}")
        else:
            st.error("MODEL NOT CONNECTED")

        selected_page = st.radio("Navigation", list(NAV_PAGES.keys()), label_visibility="collapsed")

        st.divider()
        ds = st.session_state.get("dataset_summary", {})
        if ds:
            st.caption(f"Dataset: **{ds.get('dataset_name', '')}**")
            st.caption(f"Selected: **{len(st.session_state.get('selected_records', []))}** / {ds.get('total_images', 0)}")
        metrics = st.session_state.get("metrics", {})
        if metrics:
            st.caption(f"Verified Accuracy: **{metrics.get('overall_accuracy', 0.0):.2f}%**")

    NAV_PAGES[selected_page]()


if __name__ == "__main__":
    main()
