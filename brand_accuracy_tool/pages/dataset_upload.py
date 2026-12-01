"""Dataset Upload & Recursive Folder Scanner page."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from core.dataset_scanner import SELECTION_MODES, apply_selection_mode, scan_dataset_folder


def render() -> None:
    st.header("📁 Dataset Upload & Folder Selection")

    default_path = st.session_state.get("dataset_summary", {}).get("root_dir", "")
    folder_input = st.text_input(
        "Local Dataset Folder Path",
        value=default_path,
        placeholder=r"e.g., C:\Users\YourName\Desktop\Dataset\images",
    )

    if st.button("🔍 Scan Folder Recursively", type="primary"):
        p = Path(folder_input.strip())
        if not folder_input.strip() or not p.is_dir():
            st.error(f"Folder not found: `{folder_input}`")
        else:
            with st.spinner("Scanning folders and subfolders..."):
                records, summary = scan_dataset_folder(p)
            st.session_state["scanned_records"] = records
            st.session_state["dataset_summary"] = summary
            st.session_state["selected_records"] = list(records)
            st.session_state["skipped_records"] = []
            st.success(f"Scanned {summary['total_images']} images across {summary['folder_count']} folders.")

    records = st.session_state.get("scanned_records", [])
    summary = st.session_state.get("dataset_summary", {})
    if not records:
        st.info("Enter a local dataset folder path and click **Scan Folder Recursively**.")
        return

    st.divider()
    st.subheader("Testing Scope & Sampling Mode")

    mode = st.selectbox("Select Testing Mode", SELECTION_MODES, index=0)
    selected_folders = []
    selected_brands = []
    custom_n = 10

    if mode in {"Selected folders", "All images in a folder"}:
        selected_folders = st.multiselect("Choose Folders", summary.get("folders", []), default=summary.get("folders", [])[:1])
    elif mode == "Selected brands":
        selected_brands = st.multiselect("Choose Brands", summary.get("brands", []), default=summary.get("brands", [])[:5])
    elif mode in {"Random images", "Custom number of images per folder"}:
        custom_n = st.number_input("Number of images", min_value=1, max_value=100000, value=10, step=1)

    if st.button("✅ Apply Selection Mode"):
        sel, skip = apply_selection_mode(
            records,
            mode=mode,
            selected_folders=selected_folders,
            selected_brands=selected_brands,
            custom_n=int(custom_n),
        )
        st.session_state["selected_records"] = sel
        st.session_state["skipped_records"] = skip
        st.success(f"Selected {len(sel)} images ({len(skip)} skipped).")

    sel = st.session_state.get("selected_records", [])
    skip = st.session_state.get("skipped_records", [])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Image Count", summary.get("total_images", len(records)))
    m2.metric("Selected Image Count", len(sel))
    m3.metric("Skipped Image Count", len(skip))
    m4.metric("Folder Count", summary.get("folder_count", 0))

    if sel:
        st.subheader("Selected Images Preview (first 200)")
        st.dataframe(pd.DataFrame(sel[:200])[["image_name", "folder_name", "relative_folder", "file_size_bytes", "image_path"]], use_container_width=True)
