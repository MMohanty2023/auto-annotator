from __future__ import annotations

from pathlib import Path

import streamlit as st


def render() -> None:
    st.header("Reports & Export")
    paths = st.session_state.get("last_report_paths", {})
    if not paths:
        st.info("Run an accuracy test with automatic report export enabled.")
        return
    for label, raw_path in paths.items():
        path = Path(raw_path)
        if path.is_file():
            st.download_button(f"Download {label}", path.read_bytes(), file_name=path.name, key=f"download_{label}")
        else:
            st.write(f"{label}: `{raw_path}`")
