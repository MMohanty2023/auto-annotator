from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("Folder-wise Analysis")
    data = st.session_state.get("metrics", {}).get("folder_wise", [])
    if not data:
        st.info("Run an accuracy test first.")
        return
    frame = pd.DataFrame(data)
    st.dataframe(frame, use_container_width=True)
    if not frame.empty:
        st.bar_chart(frame.set_index("Folder")["Accuracy (%)"])
