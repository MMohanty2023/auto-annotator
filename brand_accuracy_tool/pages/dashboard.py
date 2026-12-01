"""Dashboard page: KPI cards, interactive Plotly charts, and run metadata."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from core.accuracy_metrics import classify_confidence_tier


def render() -> None:
    st.header("📊 Accuracy & Annotation Dashboard")

    meta = st.session_state.get("current_session_meta", {})
    metrics = st.session_state.get("metrics", {})
    preds = st.session_state.get("prediction_rows", [])
    quality_rows = st.session_state.get("quality_rows", [])
    ds = st.session_state.get("dataset_summary", {})
    cfg = st.session_state["config"]

    # Session Metadata Banner
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Testing Date", meta.get("testing_date", "Not Run")[:19])
    c2.metric("Dataset Name", meta.get("dataset_name") or ds.get("dataset_name", "None"))
    c3.metric("Model Name", meta.get("model_name") or st.session_state["model_adapter"].backend_name)
    c4.metric("Model Version", meta.get("model_version") or cfg["model_config"].get("model_version", "-"))
    c5.metric("Testing Status", meta.get("status", "Idle"))

    if not metrics or not preds:
        st.info(
            "No accuracy test results loaded yet. Follow the workflow: "
            "**Dataset Upload** → **Excel/CSV Mapping** → **Model Configuration** → **Accuracy Testing** "
            "(or load a previous run from **Testing History**)."
        )
        return

    st.divider()

    # 8 KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Images", metrics.get("total_images", 0))
    k2.metric("Total Verified Images", metrics.get("verified_images", 0), help="Official accuracy denominator")
    k3.metric("Correct Predictions", metrics.get("correct_predictions", 0))
    k4.metric("Incorrect Predictions", metrics.get("incorrect_predictions", 0))

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Overall Accuracy", f"{metrics.get('overall_accuracy', 0.0):.2f}%")
    k6.metric("Average Confidence", f"{metrics.get('avg_confidence', 0.0):.2f}%")
    k7.metric("Total Brands", len(metrics.get("brand_wise", [])))
    k8.metric("Total Folders", len(metrics.get("folder_wise", [])))

    st.caption(
        f"Ground Truth Coverage: **{metrics.get('ground_truth_coverage', 0.0):.2f}%** | "
        f"Missing GT: **{metrics.get('missing_gt_count', 0)}** | "
        f"Macro F1: **{metrics.get('f1_macro', 0.0):.2f}%** | "
        f"Weighted F1: **{metrics.get('f1_weighted', 0.0):.2f}%**"
    )

    # Charts
    col_a, col_b = st.columns(2)
    with col_a:
        pie_df = pd.DataFrame([
            {"Status": "Correct", "Count": metrics.get("correct_predictions", 0)},
            {"Status": "Incorrect", "Count": metrics.get("incorrect_predictions", 0)},
            {"Status": "Missing / Unverified GT", "Count": metrics.get("unverified_count", 0)},
        ])
        fig_pie = px.pie(pie_df, names="Status", values="Count", title="Correct vs Incorrect Predictions", hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        high_t = cfg.get("confidence_high", 0.90)
        med_t = cfg.get("confidence_medium", 0.70)
        tiers = [classify_confidence_tier(r.get("confidence"), high_t, med_t) for r in preds]
        tier_df = pd.Series(tiers).value_counts().reset_index()
        tier_df.columns = ["Confidence Tier", "Count"]
        fig_conf = px.bar(tier_df, x="Confidence Tier", y="Count", title="Confidence Distribution", color="Confidence Tier")
        st.plotly_chart(fig_conf, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        bw = pd.DataFrame(metrics.get("brand_wise", []))
        if not bw.empty:
            fig_brand = px.bar(
                bw.sort_values("Accuracy (%)", ascending=True).tail(25),
                x="Accuracy (%)", y="Brand Name", orientation="h",
                title="Brand-wise Accuracy (Top 25 shown)",
            )
            st.plotly_chart(fig_brand, use_container_width=True)

    with col_d:
        fw = pd.DataFrame(metrics.get("folder_wise", []))
        if not fw.empty:
            fig_folder = px.bar(
                fw.sort_values("Accuracy (%)", ascending=True).tail(25),
                x="Accuracy (%)", y="Folder", orientation="h",
                title="Folder-wise Accuracy",
            )
            st.plotly_chart(fig_folder, use_container_width=True)

    col_e, col_f = st.columns(2)
    with col_e:
        cw = pd.DataFrame(metrics.get("category_wise", []))
        if not cw.empty:
            fig_cat = px.bar(cw, x="Category", y="Accuracy (%)", title="Category-wise Accuracy")
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("Category-wise Accuracy: No verified Category Ground Truth available.")

    with col_f:
        if quality_rows:
            q_df = pd.DataFrame(quality_rows)
            qc = q_df["quality_category"].value_counts().reset_index()
            qc.columns = ["Quality Category", "Count"]
            fig_q = px.pie(qc, names="Quality Category", values="Count", title="Image Quality Distribution")
            st.plotly_chart(fig_q, use_container_width=True)
        else:
            st.info("Run **Image Quality Analysis** to view Image Quality Distribution.")

    cm_labels = metrics.get("confusion_matrix_labels", [])
    cm_data = metrics.get("confusion_matrix", [])
    if cm_labels and cm_data and len(cm_labels) <= 30:
        fig_cm = px.imshow(
            cm_data, x=cm_labels, y=cm_labels,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title="Confusion Matrix", text_auto=True,
        )
        st.plotly_chart(fig_cm, use_container_width=True)
    elif len(cm_labels) > 30:
        st.info(f"Confusion matrix has {len(cm_labels)} classes — see **Reports & Export** (Sheet 12) for full matrix.")
