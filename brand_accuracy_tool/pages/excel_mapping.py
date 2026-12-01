"""Excel/CSV Ground Truth Upload, Column Mapping, and Image Matching page."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from core.ground_truth_matcher import (
    CANONICAL_FIELDS,
    auto_detect_column_mapping,
    load_ground_truth_file,
    match_dataset_with_ground_truth,
)


def render() -> None:
    st.header("📑 Excel / CSV Ground Truth Mapping")

    uploaded = st.file_uploader("Upload Excel (.xlsx/.xls) or CSV Ground Truth Reference Sheet", type=["xlsx", "xls", "csv"])
    local_gt_path = st.text_input("Or load Ground Truth file from local path", value="")

    if uploaded is not None:
        df = load_ground_truth_file(uploaded, uploaded.name)
        st.session_state["gt_df"] = df
        st.session_state["gt_mapping"] = auto_detect_column_mapping(list(df.columns))
        st.success(f"Loaded {len(df)} rows from `{uploaded.name}`.")
    elif local_gt_path.strip() and st.button("Load Local Sheet"):
        p = Path(local_gt_path.strip())
        if p.is_file():
            df = load_ground_truth_file(p, p.name)
            st.session_state["gt_df"] = df
            st.session_state["gt_mapping"] = auto_detect_column_mapping(list(df.columns))
            st.success(f"Loaded {len(df)} rows from `{p.name}`.")
        else:
            st.error(f"File not found: `{p}`")

    gt_df = st.session_state.get("gt_df")
    if gt_df is None:
        st.info("Upload an Excel or CSV sheet to map Ground Truth columns.")
        return

    st.subheader("Preview Reference Sheet (Top 20 rows)")
    st.dataframe(gt_df.head(20), use_container_width=True)

    st.subheader("Column Mapping")
    cols_options = ["(None)"] + list(gt_df.columns)
    current_map = st.session_state.get("gt_mapping", {})
    new_map = {}

    map_cols = st.columns(3)
    for idx, field in enumerate(CANONICAL_FIELDS):
        with map_cols[idx % 3]:
            cur = current_map.get(field)
            default_idx = cols_options.index(cur) if cur in cols_options else 0
            choice = st.selectbox(f"Map `{field}`", cols_options, index=default_idx, key=f"map_{field}")
            new_map[field] = None if choice == "(None)" else choice

    st.session_state["gt_mapping"] = new_map

    c1, c2, c3 = st.columns(3)
    use_fuzzy = c1.checkbox("Enable Fuzzy Matching Fallback (Secondary)", value=True)
    fuzzy_thresh = c2.slider("Fuzzy Threshold", 60, 99, int(st.session_state["config"].get("fuzzy_match_threshold", 85)))
    treat_verified = c3.checkbox("Treat Matched Labels as Verified GT", value=True)

    selected_records = st.session_state.get("selected_records", [])
    if st.button("🔗 Match Dataset Images to Ground Truth", type="primary"):
        if not selected_records:
            st.warning("No dataset images selected. Go to **Dataset Upload** first.")
        else:
            matched = match_dataset_with_ground_truth(
                selected_records,
                gt_df,
                new_map,
                use_fuzzy_fallback=use_fuzzy,
                fuzzy_threshold=fuzzy_thresh,
                treat_all_matched_as_verified=treat_verified,
            )
            st.session_state["matched_records"] = matched
            verified_n = sum(1 for r in matched if r.get("gt_verified"))
            missing_n = sum(1 for r in matched if r.get("gt_status") == "GROUND TRUTH MISSING")
            uncertain_n = sum(1 for r in matched if r.get("gt_needs_confirmation"))
            st.success(f"Matched {len(matched)} images: Verified={verified_n}, Uncertain={uncertain_n}, Missing GT={missing_n}")

    matched_records = st.session_state.get("matched_records", [])
    if matched_records:
        uncertain = [r for r in matched_records if r.get("gt_needs_confirmation")]
        if uncertain:
            st.subheader(f"⚠️ Uncertain Fuzzy Matches ({len(uncertain)}) — Manual Confirmation")
            for idx, r in enumerate(uncertain[:50]):
                col1, col2, col3 = st.columns([3, 3, 2])
                col1.write(f"**{r['image_name']}** ({r['folder_name']})")
                col2.write(f"Suggested GT Brand: `{r['actual_brand']}` ({r['gt_match_confidence']:.1f}%)")
                if col3.button("Confirm Verified", key=f"confirm_gt_{idx}"):
                    r["gt_verified"] = True
                    r["gt_needs_confirmation"] = False
                    r["gt_status"] = "VERIFIED"
                    st.rerun()

        df_m = pd.DataFrame(matched_records)
        show_cols = ["image_name", "folder_name", "actual_brand", "actual_brand_id", "actual_category", "actual_logo", "actual_symbol", "gt_status", "gt_match_type"]
        st.dataframe(df_m[show_cols], use_container_width=True)

        buf = io.BytesIO()
        df_m[show_cols].to_excel(buf, index=False)
        st.download_button(
            "⬇️ Export Verified Ground Truth (.xlsx)",
            data=buf.getvalue(),
            file_name="Verified_Ground_Truth.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
