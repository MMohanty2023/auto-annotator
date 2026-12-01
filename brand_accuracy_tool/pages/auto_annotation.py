from __future__ import annotations

from pathlib import Path

import streamlit as st

from adapters.auto_annotation_adapter import AutoAnnotationAdapter


def render() -> None:
    st.header("Auto Annotation")
    st.caption("Uses the existing OCR/annotation pipeline through a non-destructive adapter.")
    records = st.session_state.get("selected_records", []) or []
    if not records:
        st.info("Select images in Dataset Upload first.")
        return
    keyword = st.text_input("Brand/logo keyword", value="")
    max_images = st.number_input("Images to process", min_value=1, max_value=len(records), value=min(10, len(records)))
    if st.button("Run Existing Auto Annotation", type="primary"):
        if not keyword.strip():
            st.error("Enter a keyword before running annotation.")
            return
        adapter = AutoAnnotationAdapter()
        ok, status = adapter.check_easyocr_status()
        if not ok:
            st.error(status)
            return
        output_dir = Path(st.session_state["config"].get("desktop_output_dir", "outputs")) / "Auto_Annotation"
        results = []
        with st.spinner("Running existing auto-annotation pipeline..."):
            for record in records[: int(max_images)]:
                result = adapter.annotate_image_keyword_ocr(
                    record["image_path"], keyword=keyword.strip(),
                    save_visual_dir=output_dir / "images", save_txt_dir=output_dir / "labels",
                )
                results.append(result)
                st.session_state["db"].upsert_auto_annotation(result)
        st.session_state["auto_annotations"] = results
        st.success(f"Processed {len(results)} images. Originals were not overwritten.")
    if st.session_state.get("auto_annotations"):
        st.dataframe(st.session_state["auto_annotations"], use_container_width=True)
