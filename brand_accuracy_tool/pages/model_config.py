"""Model Configuration page."""

from __future__ import annotations

import streamlit as st

from adapters.model_adapter import create_model_adapter
from config.settings import save_config

BACKENDS = [
    "Not Connected",
    "YOLO (Ultralytics .pt)",
    "ONNX Runtime (.onnx)",
    "REST API Endpoint",
    "Precomputed Predictions (CSV/Excel)",
]


def render() -> None:
    st.header("🧠 Model Configuration")

    cfg = st.session_state["config"]
    mc = cfg.get("model_config", {})

    cur_backend = mc.get("backend", "Not Connected")
    idx = BACKENDS.index(cur_backend) if cur_backend in BACKENDS else 0

    backend = st.selectbox("Model Backend / Prediction Pipeline", BACKENDS, index=idx)

    col1, col2 = st.columns(2)
    with col1:
        model_path = st.text_input("Model File Path (.pt / .onnx / .csv / .xlsx)", value=mc.get("model_path", ""))
        classes_path = st.text_input("Classes File Path (optional classes.txt)", value=mc.get("classes_path", ""))
        api_endpoint = st.text_input("REST API Endpoint (if REST API backend)", value=mc.get("api_endpoint", ""))
        model_version = st.text_input("Model Version", value=mc.get("model_version", "v1.0"))

    with col2:
        input_w = st.number_input("Input Width", min_value=32, max_value=4096, value=int(mc.get("input_width", 640)))
        input_h = st.number_input("Input Height", min_value=32, max_value=4096, value=int(mc.get("input_height", 640)))
        batch_size = st.number_input("Batch Size", min_value=1, max_value=256, value=int(mc.get("batch_size", 1)))
        conf_thresh = st.slider("Confidence Threshold", 0.01, 0.99, float(mc.get("confidence_threshold", 0.50)), 0.01)
        preprocessing = st.selectbox("Image Preprocessing", ["RGB Resize", "Letterbox (YOLO default)", "Grayscale"], index=0)

    if st.button("🔌 Save & Connect Model", type="primary"):
        new_mc = {
            "backend": backend,
            "model_path": model_path.strip(),
            "classes_path": classes_path.strip(),
            "api_endpoint": api_endpoint.strip(),
            "model_version": model_version.strip(),
            "input_width": int(input_w),
            "input_height": int(input_h),
            "batch_size": int(batch_size),
            "confidence_threshold": float(conf_thresh),
            "preprocessing": preprocessing,
        }
        cfg["model_config"] = new_mc
        save_config(cfg)

        adapter = create_model_adapter(new_mc)
        ok, msg = adapter.load()
        st.session_state["model_adapter"] = adapter
        if ok:
            st.success(f"✅ {msg}")
        else:
            st.error(f"❌ {msg}")

    st.divider()
    adapter = st.session_state["model_adapter"]
    info = adapter.get_model_info()
    if info["connected"]:
        st.success(f"Status: **{info['status']}** | Classes: **{info['num_classes']}**")
    else:
        st.error("Status: **MODEL NOT CONNECTED** — Configure and connect a real model or precomputed predictions file above.")
