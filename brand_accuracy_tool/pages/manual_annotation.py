from __future__ import annotations

import streamlit as st

from adapters.manual_annotation_adapter import ManualAnnotationAdapter
from core.reference_matching import suggest_annotations_from_references


def render() -> None:
    st.header("Manual Annotation")
    st.caption("The original PyQt annotation tool remains available and is launched separately.")
    entry = st.text_input("Existing manual annotation script", value="Annotation.py")
    if st.button("Open Existing Manual Annotation Tool", type="primary"):
        ok, message = ManualAnnotationAdapter().launch_legacy_gui(entry)
        (st.success if ok else st.error)(message)
    annotations = st.session_state["db"].list_manual_annotations()
    if annotations:
        st.subheader("Saved Manual Annotations")
        st.dataframe(annotations, use_container_width=True)
    else:
        st.info("No manual annotations have been saved yet.")

    references = st.session_state["db"].list_manual_annotations(only_references=True)
    targets = st.session_state.get("selected_records", []) or []
    if references and targets and st.button("Suggest From Verified Reference Images"):
        with st.spinner("Comparing verified references with selected images..."):
            suggestions = suggest_annotations_from_references(
                references, targets, st.session_state.get("model_adapter")
            )
        st.session_state["reference_suggestions"] = suggestions

    suggestions = st.session_state.get("reference_suggestions", []) or []
    if suggestions:
        st.subheader("Reference Suggestions (Unverified)")
        st.warning("These suggestions are never added to official Ground Truth automatically.")
        st.dataframe(suggestions, use_container_width=True)
