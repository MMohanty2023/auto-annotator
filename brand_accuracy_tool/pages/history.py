from __future__ import annotations

import pandas as pd
import streamlit as st


def render() -> None:
    st.header("Testing History")
    sessions = st.session_state["db"].list_sessions()
    if not sessions:
        st.info("No testing sessions saved yet.")
        return
    st.dataframe(pd.DataFrame(sessions), use_container_width=True)
