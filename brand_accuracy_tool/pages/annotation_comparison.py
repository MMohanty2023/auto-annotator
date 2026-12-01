from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("Annotation Comparison")
    rows = st.session_state.get("prediction_rows", []) or []
    if not rows:
        st.info("Run predictions first.")
        return
    auto = {r.get("image_name"): r for r in st.session_state["db"].list_auto_annotations()}
    manual = {r.get("image_name"): r for r in st.session_state["db"].list_manual_annotations()}
    comparison = []
    for row in rows:
        name = row.get("image_name", "")
        comparison.append({
            "Image Name": name,
            "Ground Truth": row.get("actual_brand", "") or row.get("gt_status", ""),
            "Auto Annotation": auto.get(name, {}).get("predicted_brand", ""),
            "Manual Annotation": manual.get(name, {}).get("brand_name", ""),
            "Model Prediction": row.get("predicted_brand", ""),
            "Model vs Ground Truth": row.get("is_correct"),
            "Confidence": row.get("confidence"),
        })
    st.dataframe(pd.DataFrame(comparison), use_container_width=True)
