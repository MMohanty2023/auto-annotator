from __future__ import annotations

import streamlit as st

from config.settings import save_config


def render() -> None:
    st.header("Settings")
    cfg = st.session_state["config"]
    cfg["desktop_output_dir"] = st.text_input("Output directory", cfg.get("desktop_output_dir", ""))
    cfg["confidence_high"] = st.slider("High confidence threshold", 0.0, 1.0, float(cfg.get("confidence_high", .9)), .01)
    cfg["confidence_medium"] = st.slider("Medium confidence threshold", 0.0, 1.0, float(cfg.get("confidence_medium", .7)), .01)
    cfg["auto_normalize_brands"] = st.checkbox("Normalize case/spaces/punctuation", bool(cfg.get("auto_normalize_brands", True)))
    if st.button("Save Settings", type="primary"):
        save_config(cfg)
        st.success("Settings saved locally.")
