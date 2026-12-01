from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("Brand-wise Analysis")
    data = st.session_state.get("metrics", {}).get("brand_wise", [])
    if not data:
        st.info("Run an accuracy test with verified Ground Truth first.")
        return
    frame = pd.DataFrame(data)
    st.dataframe(frame.sort_values("Accuracy (%)"), use_container_width=True)
    st.bar_chart(frame.set_index("Brand Name")["Accuracy (%)"])
