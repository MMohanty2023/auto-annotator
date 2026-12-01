from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("Image Review")
    rows = st.session_state.get("prediction_rows", []) or []
    if not rows:
        st.info("Run an accuracy test first.")
        return
    status = st.selectbox("Filter", ["All", "Correct", "Incorrect", "Missing Ground Truth", "Low Confidence"])
    filtered = rows
    if status == "Correct":
        filtered = [r for r in rows if r.get("is_correct") is True]
    elif status == "Incorrect":
        filtered = [r for r in rows if r.get("is_correct") is False]
    elif status == "Missing Ground Truth":
        filtered = [r for r in rows if not r.get("gt_verified")]
    elif status == "Low Confidence":
        filtered = [r for r in rows if r.get("confidence") is not None and r["confidence"] < .70]
    st.dataframe(pd.DataFrame(filtered), use_container_width=True)
