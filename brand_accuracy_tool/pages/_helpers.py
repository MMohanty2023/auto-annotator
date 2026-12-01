from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def rows_frame(rows: list[dict[str, Any]], columns: list[str] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if columns:
        for column in columns:
            if column not in frame.columns:
                frame[column] = ""
        frame = frame[columns]
    return frame


def require_rows(key: str, message: str) -> list[dict[str, Any]]:
    rows = st.session_state.get(key, []) or []
    if not rows:
        st.info(message)
    return rows
