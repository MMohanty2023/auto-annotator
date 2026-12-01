from __future__ import annotations

import pandas as pd
import streamlit as st

from core.image_quality import analyze_dataset_quality


def render() -> None:
    st.header("Image Quality Analysis")
    records = st.session_state.get("selected_records", []) or []
    if not records:
        st.info("Select a dataset first.")
        return
    if st.button("Analyze Selected Images"):
        rows = analyze_dataset_quality(records)
        st.session_state["quality_rows"] = rows
    rows = st.session_state.get("quality_rows", []) or []
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
