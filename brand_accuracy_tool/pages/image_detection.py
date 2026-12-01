"""AI IMAGE DETECTION & ACCURACY TESTING page."""

from __future__ import annotations

import getpass
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from adapters.model_adapter import create_model_adapter
from config.settings import WORKSPACE_ROOT, get_output_base_dir, save_config
from core import image_detection as det
from core.ground_truth_matcher import auto_detect_column_mapping, load_ground_truth_file
from database.detection_store import DetectionStore

YOLO_BACKEND = "YOLO (Ultralytics .pt)"
FILE_TYPES = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"]
PAGE_SIZE = 12
BLUE = "#257de0"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


# ====================================================================== helpers
def _store() -> DetectionStore:
    if "det_store" not in st.session_state:
        st.session_state["det_store"] = DetectionStore()
    return st.session_state["det_store"]


@st.cache_resource(show_spinner=False)
def _load_model(model_path: str, conf: float, version: str, mtime: float):
    """Load the real YOLO model once per (path, threshold, file version)."""
    adapter = create_model_adapter({
        "backend": YOLO_BACKEND, "model_path": model_path,
        "confidence_threshold": conf, "model_version": version,
    })
    ok, msg = adapter.load()
    return adapter, ok, msg


def _default_model_path(cfg: Dict[str, Any]) -> str:
    current = (cfg.get("model_config") or {}).get("model_path", "")
    if current and current.lower().endswith(".pt") and Path(current).is_file():
        return current
    candidate = WORKSPACE_ROOT.parent / "New folder" / "New folder" / "best.pt"
    return str(candidate) if candidate.is_file() else current


def _badge(status: str) -> str:
    s = det.STATUS_STYLE.get(status, {"color": "#8a8a8a", "icon": "•", "label": status})
    return (f"<span style='display:inline-block;padding:2px 10px;border-radius:12px;"
            f"background:{s['color']};color:#111;font-weight:600;font-size:0.85rem'>"
            f"{s['icon']} {status}</span>")


def _pct(v: Optional[float], digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}%"


def _conf_text(row: Dict[str, Any]) -> str:
    if str(row.get("predicted_brand") or "").upper() in ("", "NO DETECTION") or row.get("confidence") is None:
        return "—"
    return f"{float(row['confidence']) * 100:.1f}%"


@st.cache_data(show_spinner=False, max_entries=400)
def _render_image(path: str, dets_json: str, max_side: int) -> Optional[bytes]:
    """Open the original image (read-only), draw the model's boxes on a copy, return PNG bytes."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            dets = json.loads(dets_json or "[]")
            if dets:
                draw = ImageDraw.Draw(im)
                lw = max(2, int(max(im.size) / 250))
                try:
                    font = ImageFont.truetype("arial.ttf", max(12, int(max(im.size) / 40)))
                except OSError:
                    font = ImageFont.load_default()
                for i, d in enumerate(dets[:5]):
                    x1, y1, x2, y2 = [float(v) for v in d["box"]]
                    color = (37, 125, 224) if i == 0 else (244, 114, 48)
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
                    label = f"{d['class_name']} {d['confidence'] * 100:.0f}%"
                    tb = draw.textbbox((x1, y1), label, font=font)
                    ty = max(0, y1 - (tb[3] - tb[1]) - 4)
                    draw.rectangle([x1, ty, x1 + (tb[2] - tb[0]) + 6, ty + (tb[3] - tb[1]) + 4], fill=color)
                    draw.text((x1 + 3, ty + 1), label, fill=(255, 255, 255), font=font)
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:
        return None


def _plot_layout(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=12), hoverlabel=dict(bgcolor="white"), **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def _sheet_from_session() -> Optional[det.SheetGroundTruth]:
    df = st.session_state.get("det_gt_df")
    mapping = st.session_state.get("det_gt_mapping") or {}
    if df is None or not mapping.get("brand_name"):
        return None
    return det.SheetGroundTruth(df, mapping, st.session_state.get("det_gt_name", "Excel/CSV Ground Truth"))


def _current_rows(scope: str, run_id: Optional[int]) -> List[Dict[str, Any]]:
    store = _store()
    if scope == "all":
        results = store.get_latest_results_per_image()
    elif run_id:
        results = store.get_run_results(run_id)
    else:
        results = []
    runs = {r["id"]: r for r in store.list_runs()}
    for r in results:
        r["model_version"] = (runs.get(r["run_id"]) or {}).get("model_version", "")
    adapter = st.session_state.get("model_adapter")
    class_names = getattr(adapter, "class_names", {}) if getattr(adapter, "connected", False) else {}
    return det.build_evaluation_rows(
        results, store, _sheet_from_session(), class_names,
        use_name_suggestions=st.session_state.get("det_use_suggestions", True),
    )


# ================================================================ model panel
def _model_panel() -> Any:
    cfg = st.session_state["config"]
    adapter = st.session_state.get("model_adapter")
    mc0 = cfg.get("model_config", {}) or {}
    # Auto-connect the configured YOLO model (cached) so detection works as soon as the page opens.
    if not getattr(adapter, "connected", False) and mc0.get("backend") == YOLO_BACKEND \
            and Path(mc0.get("model_path", "")).is_file() and not st.session_state.get("det_autoload_failed"):
        p = Path(mc0["model_path"])
        with st.spinner(f"Loading model {p.name}..."):
            loaded, ok, msg = _load_model(str(p), float(mc0.get("confidence_threshold", 0.50)),
                                          mc0.get("model_version", "v1.0"), p.stat().st_mtime)
        if ok:
            st.session_state["model_adapter"] = adapter = loaded
        else:
            st.session_state["det_autoload_failed"] = msg
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        with c1:
            if getattr(adapter, "connected", False):
                info = det.model_display_info(adapter)
                st.markdown(f"**Model connected:** `{info['model_name']}` · {adapter.backend_name} · "
                            f"{len(adapter.class_names)} classes · confidence threshold "
                            f"**{info['confidence_threshold']}**")
                names = [str(n) for n in adapter.class_names.values()]
                unverified = sum(1 for n in names if n.upper().startswith("UNVERIFIED_"))
                if names and unverified / len(names) > 0.05:
                    st.warning(f"{unverified} of {len(names)} class names in this model start with 'UNVERIFIED_'. "
                               "This class-name table may not match the trained weights - check predictions carefully.")
                caps = adapter.get_capabilities() if hasattr(adapter, "get_capabilities") else {}
                unsupported = [k.replace("_", " ").title() for k, v in caps.items() if not v]
                if unsupported:
                    st.caption("Not produced by this model (shown as 'Not supported'): " + ", ".join(unsupported))
            else:
                st.error("🔌 MODEL NOT CONNECTED — connect your trained brand model to run detection.")
        with c2:
            with st.expander("Connect / change model", expanded=not getattr(adapter, "connected", False)):
                mc = cfg.get("model_config", {})
                path = st.text_input("YOLO model file (.pt)", value=_default_model_path(cfg), key="det_model_path")
                conf = st.slider("Confidence threshold", 0.05, 0.95,
                                 float(mc.get("confidence_threshold", 0.50)), 0.05, key="det_conf",
                                 help="0.50 matches your original prediction script (test.py).")
                version = st.text_input("Model version label", value=mc.get("model_version", "v1.0"), key="det_version")
                if st.button("Connect model", type="primary", key="det_connect"):
                    p = Path(path.strip().strip('"'))
                    if not p.is_file():
                        st.error(f"File not found: {p}")
                    else:
                        with st.spinner("Loading model..."):
                            new_adapter, ok, msg = _load_model(str(p), float(conf), version, p.stat().st_mtime)
                        if ok:
                            new_mc = dict(mc)
                            new_mc.update({"backend": YOLO_BACKEND, "model_path": str(p),
                                           "confidence_threshold": float(conf), "model_version": version})
                            cfg["model_config"] = new_mc
                            save_config(cfg)
                            st.session_state["model_adapter"] = new_adapter
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
    return st.session_state.get("model_adapter")


# ================================================================== tab: run
def _tab_upload(adapter) -> None:
    st.subheader("1 · Upload images")
    source = st.radio("Image source", ["Upload files", "Upload a folder", "Local folder path"],
                      horizontal=True, key="det_source")
    items: List[Dict[str, Any]] = []
    uploads = []
    if source == "Upload files":
        uploads = st.file_uploader("Drag and drop images (JPG, JPEG, PNG, WEBP, BMP, TIFF)", type=FILE_TYPES,
                                   accept_multiple_files=True, key="det_files") or []
    elif source == "Upload a folder":
        uploads = st.file_uploader("Select a folder of images", type=FILE_TYPES,
                                   accept_multiple_files="directory", key="det_dir") or []
    else:
        folder = st.text_input("Local folder (scanned recursively, images are read in place and never modified)",
                               key="det_folder")
        if folder.strip():
            try:
                items = det.scan_local_folder(folder.strip().strip('"'))
                st.caption(f"Found **{len(items)}** supported images.")
            except Exception as exc:
                st.error(str(exc))

    if uploads:
        uploads = [u for u in uploads if det.is_supported_image(u.name)]
        items = [{"image_name": Path(u.name).name, "source_path": u.name, "_upload": u} for u in uploads]
        st.caption(f"**{len(items)}** image(s) selected.")

    if not items:
        st.info("Upload one or more images, a folder, or enter a local folder path to begin.")
        return

    # Original images before processing
    st.markdown("**Original images (before processing)**")
    preview = items[:8]
    cols = st.columns(min(4, len(preview)))
    for i, it in enumerate(preview):
        with cols[i % len(cols)]:
            try:
                if "_upload" in it:
                    img = Image.open(io.BytesIO(it["_upload"].getvalue()))
                else:
                    img = Image.open(it["image_path"])
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((360, 360))
                st.image(img, caption=it["image_name"][:40], width="stretch")
            except Exception as exc:
                st.warning(f"{it['image_name']}: cannot preview ({exc})")
    if len(items) > len(preview):
        st.caption(f"... and {len(items) - len(preview)} more")

    st.subheader("2 · Batch size")
    c1, c2, c3 = st.columns(3)
    with c1:
        choice = st.selectbox("Images to test", ["All selected", "1", "10", "25", "50", "100", "Custom"], key="det_batch")
    with c2:
        custom = st.number_input("Custom number", 1, max(1, len(items)), min(5, len(items)), key="det_custom",
                                 disabled=choice != "Custom")
    with c3:
        mode = st.radio("Selection", ["First N", "Random N"], horizontal=True, key="det_mode")
    count = None if choice == "All selected" else (int(custom) if choice == "Custom" else int(choice))

    st.subheader("3 · Ground Truth (optional)")
    _gt_controls()

    st.divider()
    if not getattr(adapter, "connected", False):
        st.error("MODEL NOT CONNECTED — connect the model above. Images will not be marked as predicted.")
        return
    n = len(items) if count is None else min(count, len(items))
    if st.button(f"🚀 Run AI detection on {n} image(s)", type="primary", key="det_run"):
        batch = det.select_batch(items, count, "random" if mode == "Random N" else "first")
        prepared = []
        for it in batch:
            if "_upload" in it:
                try:
                    stored = det.store_uploaded_image(it["source_path"], it["_upload"].getvalue())
                    prepared.append(stored)
                except Exception as exc:
                    prepared.append({"image_name": it["image_name"], "image_path": "", "source_path": it["source_path"],
                                     "relative_folder": "", "image_hash": "", "_store_error": str(exc)})
            else:
                prepared.append(it)
        bar = st.progress(0.0, text="Starting...")

        def cb(i, total, name):
            bar.progress(i / total, text=f"Processing {i}/{total}: {name}")

        run_id, counts = det.run_detection_batch(prepared, adapter, _store(),
                                                 input_mode=source.lower(), progress_cb=cb)
        bar.progress(1.0, text="Done")
        st.session_state["det_run_id"] = run_id
        st.session_state["det_selected"] = None
        st.session_state["det_page"] = 0
        st.success(f"Run #{run_id} complete: {counts['processed']} processed, {counts['failed']} failed. "
                   "Open **Results & Verification**.")
        rows = _current_rows("run", run_id)
        _summary_tiles(det.summarize(rows))


def _gt_controls() -> None:
    st.caption("Ground Truth is taken from (in order): your confirmed verifications → previously verified manual "
               "annotations → a verified Excel/CSV sheet. Without it, an image is **never** marked correct.")
    up = st.file_uploader("Verified Ground Truth sheet (Excel/CSV), matched by exact image path / filename",
                          type=["xlsx", "xls", "csv"], key="det_gt_file")
    if up is not None and st.session_state.get("det_gt_name") != up.name:
        try:
            st.session_state["det_gt_df"] = load_ground_truth_file(up, up.name)
            st.session_state["det_gt_name"] = up.name
            st.session_state["det_gt_mapping"] = auto_detect_column_mapping(list(st.session_state["det_gt_df"].columns))
        except Exception as exc:
            st.error(f"Could not read sheet: {exc}")
    df = st.session_state.get("det_gt_df")
    if df is not None:
        cols = ["(none)"] + list(df.columns)
        mp = st.session_state.get("det_gt_mapping") or {}
        st.caption(f"Sheet **{st.session_state.get('det_gt_name')}** - {len(df)} rows. Confirm the column mapping:")
        c = st.columns(6)
        fields = [("image_name", "Image name"), ("image_path", "Image path"), ("brand_name", "Actual brand"),
                  ("brand_id", "Brand ID"), ("category", "Category"), ("correct_annotation", "Verified flag")]
        new_mp = {}
        for (field, label), col in zip(fields, c):
            cur = mp.get(field)
            new = col.selectbox(label, cols, index=cols.index(cur) if cur in cols else 0, key=f"det_map_{field}")
            new_mp[field] = None if new == "(none)" else new
        new_mp["product_name"] = mp.get("product_name")
        st.session_state["det_gt_mapping"] = new_mp
        if not new_mp.get("brand_name"):
            st.warning("Map the 'Actual brand' column, otherwise the sheet is ignored.")
        if st.button("Remove sheet", key="det_gt_clear"):
            for k in ("det_gt_df", "det_gt_name", "det_gt_mapping"):
                st.session_state.pop(k, None)
            st.rerun()
    st.session_state["det_use_suggestions"] = st.checkbox(
        "Suggest labels from 'Brand__file.jpg' names / brand sub-folders (suggestions stay UNVERIFIED "
        "until you confirm them)", value=st.session_state.get("det_use_suggestions", True),
        key="det_use_suggestions_cb")


# ============================================================ summary tiles
def _summary_tiles(s: Dict[str, Any]) -> None:
    r1 = st.columns(4)
    r1[0].metric("Total images", s["total"])
    r1[1].metric("Successfully processed", s["processed"])
    r1[2].metric("Failed images", s["failed"])
    r1[3].metric("No detection", s["no_detection"])
    r2 = st.columns(4)
    r2[0].metric("✅ Correct", s["correct"])
    r2[1].metric("❌ Incorrect", s["incorrect"])
    r2[2].metric("⚠️/➖ Unverified", s["unverified"], help="Needs manual verification + Ground Truth missing")
    m = s.get("metrics") or {}
    r2[3].metric("Average model confidence", _pct(m.get("avg_confidence")) if m.get("detected_images") else "—",
                 help="How sure the model is about its own predictions. This is NOT accuracy.")
    acc = s["verified_accuracy"]
    with st.container(border=True):
        if acc is None:
            st.markdown("### Overall verified accuracy: **NOT EVALUATED**")
            st.caption("No image in this selection has verified Ground Truth yet. Verify images in "
                       "**Results & Verification** to measure accuracy.")
        else:
            st.markdown(f"### Overall verified accuracy: **{acc:.2f}%**")
            st.caption(f"= {s['correct']} correct / {s['verified']} verified predictions × 100. "
                       f"{s['unverified']} unverified and {s['failed']} failed image(s) are excluded.")


# =================================================== tab: results & verify
def _scope_picker(key: str) -> tuple[str, Optional[int]]:
    runs = _store().list_runs()
    if not runs:
        return "run", None
    labels = {f"Run #{r['id']} · {r['created_at']} · {r['processed_images']}/{r['total_images']} processed · "
              f"{r['model_name']}": r["id"] for r in runs}
    options = list(labels) + ["All images ever tested (latest prediction per image)"]
    current = st.session_state.get("det_run_id")
    idx = next((i for i, (k, v) in enumerate(labels.items()) if v == current), 0)
    choice = st.selectbox("Results to show", options, index=idx, key=key)
    if choice.startswith("All images"):
        return "all", None
    return "run", labels[choice]


def _tab_results() -> None:
    scope, run_id = _scope_picker("det_scope_results")
    if scope == "run" and not run_id:
        st.info("No detection runs yet. Run detection in **Upload & Detect** first.")
        return
    rows = _current_rows(scope, run_id)
    if not rows:
        st.info("This run has no results.")
        return
    summary = det.summarize(rows)
    _summary_tiles(summary)
    _bulk_suggestion_confirm(rows)

    st.subheader("Image results")
    c1, c2 = st.columns([3, 2])
    with c1:
        status_filter = st.multiselect("Filter by status", det.ALL_STATUSES, default=[], key="det_status_filter",
                                       placeholder="All statuses")
    with c2:
        search = st.text_input("Search image / brand", key="det_search")
    view = [r for r in rows if (not status_filter or r["status"] in status_filter)]
    if search.strip():
        q = search.strip().lower()
        view = [r for r in view if q in (r.get("image_name", "") + " " + str(r.get("predicted_brand") or "") + " "
                                          + str(r.get("actual_brand") or "")).lower()]
    st.caption(f"{len(view)} image(s)")

    pages = max(1, (len(view) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(st.session_state.get("det_page", 0), pages - 1)
    pc = st.columns([1, 2, 1])
    if pc[0].button("◀ Previous", disabled=page == 0, key="det_prev"):
        st.session_state["det_page"] = page - 1
        st.rerun()
    pc[1].markdown(f"<div style='text-align:center'>Page {page + 1} of {pages}</div>", unsafe_allow_html=True)
    if pc[2].button("Next ▶", disabled=page >= pages - 1, key="det_next"):
        st.session_state["det_page"] = page + 1
        st.rerun()

    chunk = view[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]
    grid = st.columns(4)
    for i, r in enumerate(chunk):
        with grid[i % 4]:
            with st.container(border=True):
                png = _render_image(r.get("image_path", ""), json.dumps(r.get("raw_detections") or []), 360)
                if png:
                    st.image(png, width="stretch")
                else:
                    st.caption("(image unavailable)")
                st.markdown(_badge(r["status"]), unsafe_allow_html=True)
                st.markdown(f"**{r.get('image_name', '')[:38]}**")
                st.caption(f"Detected: **{r.get('predicted_brand') or '—'}** · Confidence {_conf_text(r)}")
                st.caption(f"Actual: **{r.get('actual_brand') or ('suggested: ' + r['suggested_brand'] if r.get('suggested_brand') else '—')}**")
                if st.button("View details / verify", key=f"det_sel_{r['id']}"):
                    st.session_state["det_selected"] = r["id"]
                    st.rerun()

    sel_id = st.session_state.get("det_selected")
    sel = next((r for r in rows if r["id"] == sel_id), None)
    if sel:
        st.divider()
        _detail_view(sel)


def _bulk_suggestion_confirm(rows: List[Dict[str, Any]]) -> None:
    pending = [r for r in rows if r["status"] == det.NEEDS_REVIEW and r.get("suggested_brand") and r.get("image_hash")]
    if not pending:
        return
    with st.expander(f"⚠️ {len(pending)} image(s) have an unverified label suggested by the filename / folder name"):
        st.caption("These labels come from your dataset's naming convention, not from the model. They are excluded "
                   "from accuracy until a person confirms them. Review the table before confirming.")
        st.dataframe(pd.DataFrame([{"Image": r["image_name"], "Suggested actual brand": r["suggested_brand"],
                                    "Model prediction": r.get("predicted_brand")} for r in pending]),
                     width="stretch", height=220)
        ok = st.checkbox(f"I have checked these {len(pending)} labels and confirm they are the correct actual brands",
                         key="det_bulk_ok")
        if st.button("Confirm suggested labels as verified Ground Truth", disabled=not ok, key="det_bulk_btn"):
            user = st.session_state.get("det_user") or ""
            for r in pending:
                _store().save_verified_gt(
                    r["image_hash"], r["image_name"], r.get("source_path") or r.get("image_path", ""),
                    brand_name=r["suggested_brand"], source="filename/folder label (confirmed)",
                    verified_by=user, notes="Bulk-confirmed from dataset naming convention",
                    model_prediction=r.get("predicted_brand"), model_confidence=r.get("confidence"))
            st.success(f"Saved {len(pending)} verified Ground Truth records.")
            st.rerun()


def _detail_view(r: Dict[str, Any]) -> None:
    adapter = st.session_state.get("model_adapter")
    caps = adapter.get_capabilities() if getattr(adapter, "connected", False) and hasattr(adapter, "get_capabilities") else {}
    ns = "Not supported by model"
    st.subheader(f"Detailed view · {r.get('image_name')}")
    st.markdown(_badge(r["status"]), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        png = _render_image(r.get("image_path", ""), "[]", 900)
        if png:
            st.image(png, caption="Original image", width="stretch")
    with c2:
        png = _render_image(r.get("image_path", ""), json.dumps(r.get("raw_detections") or []), 900)
        if png:
            st.image(png, caption="Model detections (blue = top prediction)", width="stretch")

    # Confidence vs accuracy — two separate metrics
    mc1, mc2 = st.columns(2)
    with mc1, st.container(border=True):
        st.markdown("**Model confidence**")
        st.markdown(f"## {_conf_text(r)}")
        st.caption("How confident the model is about its own prediction.")
    with mc2, st.container(border=True):
        st.markdown("**Verified accuracy (this image)**")
        ic = r.get("individual_correctness")
        st.markdown(f"## {'ACCURACY: NOT EVALUATED' if ic is None else f'{ic:.0f}%'}")
        st.caption("Individual image correctness - whether this one prediction matches verified Ground Truth. "
                   "It is not the model's general accuracy.")

    def opt(v, cap=None):
        if cap is not None and not caps.get(cap, False):
            return ns
        return v if (v not in (None, "")) else "—"

    actual_id = r.get("actual_brand_id") or ""
    if actual_id and r.get("actual_brand_id_source"):
        actual_id = f"{actual_id} ({r['actual_brand_id_source']})"
    table = [
        ("Original Image", r.get("source_path") or r.get("image_path")),
        ("Detected Brand", r.get("predicted_brand") or "—"),
        ("Actual Brand", r.get("actual_brand") or (f"Not verified (suggested: {r['suggested_brand']})"
                                                   if r.get("suggested_brand") else "Ground Truth missing")),
        ("Predicted Brand ID", r.get("predicted_brand_id") or "—"),
        ("Actual Brand ID", actual_id or "—"),
        ("Category", r.get("actual_category") or opt(r.get("predicted_category"), "category")),
        ("Product Name", r.get("actual_product") or opt(None, "product_name")),
        ("Logo Detection", opt(r.get("predicted_logo"), "logo")),
        ("Symbol Detection", opt(r.get("predicted_symbol"), "symbol")),
        ("Text / OCR", opt(None, "ocr_text")),
        ("Confidence Score", _conf_text(r)),
        ("Top 3 Predictions", det._top3_text(r.get("top3_predictions")) or "—"),
        ("Verification Status", r["status"]),
        ("Ground Truth Source", r.get("gt_source", "")),
        ("Processing Time", f"{r['processing_time_ms']:.0f} ms" if r.get("processing_time_ms") is not None else "—"),
        ("Model Version", r.get("model_version", "")),
    ]
    if r.get("error_message"):
        table.append(("Error", r["error_message"]))
    st.table(pd.DataFrame(table, columns=["Parameter", "Result"]).set_index("Parameter"))

    _verification_form(r)

    audit = _store().get_audit_log(r.get("image_hash")) if r.get("image_hash") else []
    if audit:
        with st.expander(f"Audit history for this image ({len(audit)})"):
            st.dataframe(pd.DataFrame(audit), width="stretch")


def _verification_form(r: Dict[str, Any]) -> None:
    st.markdown("#### Manual verification")
    if not r.get("image_hash"):
        st.info("This image could not be read, so it cannot be verified.")
        return
    pred = r.get("predicted_brand") or ""
    has_pred = pred and pred.upper() != "NO DETECTION"
    store = _store()
    current = store.get_verified_gt(r["image_hash"])
    user = st.session_state.get("det_user") or ""

    if has_pred and not current:
        cc = st.columns([3, 2])
        cc[0].caption(f"Model predicted **{pred}**. If that is the brand in the image, confirm it:")
        if cc[1].button("✅ Confirm prediction is correct", key=f"det_confirm_{r['id']}"):
            store.save_verified_gt(r["image_hash"], r["image_name"], r.get("source_path") or r.get("image_path", ""),
                                   brand_name=pred, brand_id=str(r.get("predicted_brand_id") or ""),
                                   source="manual (prediction confirmed by user)", verified_by=user,
                                   model_prediction=pred, model_confidence=r.get("confidence"), action="CONFIRM")
            st.rerun()

    default_brand = (current or {}).get("brand_name") or r.get("actual_brand") or r.get("suggested_brand") or ""
    with st.form(key=f"det_form_{r['id']}"):
        st.caption("Enter or correct the actual brand. Saved values become verified Ground Truth.")
        f1, f2, f3 = st.columns(3)
        brand = f1.text_input("Actual brand name", value=default_brand)
        brand_id = f2.text_input("Brand ID", value=(current or {}).get("brand_id") or r.get("actual_brand_id") or "")
        category = f3.text_input("Category", value=(current or {}).get("category") or r.get("actual_category") or "")
        product = st.text_input("Product name (optional)", value=(current or {}).get("product_name") or "")
        notes = st.text_input("Notes (optional)")
        ok = st.checkbox("I confirm this is the verified actual brand for this image")
        if st.form_submit_button("Save verified Ground Truth", type="primary"):
            if not brand.strip():
                st.error("Enter the actual brand name.")
            elif not ok:
                st.error("Tick the confirmation box to save verified Ground Truth.")
            else:
                store.save_verified_gt(r["image_hash"], r["image_name"], r.get("source_path") or r.get("image_path", ""),
                                       brand_name=brand, brand_id=brand_id, category=category, product_name=product,
                                       source="manual", verified_by=user, notes=notes,
                                       model_prediction=pred or None, model_confidence=r.get("confidence"))
                st.rerun()
    if current:
        st.caption(f"Verified by {current.get('verified_by') or 'unknown'} at {current.get('verified_at')} "
                   f"({current.get('source')}).")
        if st.button("Remove this verification", key=f"det_revoke_{r['id']}"):
            store.revoke_verified_gt(r["image_hash"], user=user, note="Removed from detail view")
            st.rerun()


# ======================================================== tab: accuracy
def _tab_accuracy() -> None:
    scope, run_id = _scope_picker("det_scope_acc")
    if scope == "run" and not run_id:
        st.info("No detection runs yet.")
        return
    rows = _current_rows(scope, run_id)
    s = det.summarize(rows)
    m = s.get("metrics") or {}
    verified = s["verified"]
    st.caption("Official accuracy uses only images with verified Ground Truth. Unverified and missing Ground Truth "
               "are excluded. Model confidence is reported separately and is not accuracy.")

    if not verified:
        st.warning("ACCURACY: NOT EVALUATED - no verified Ground Truth in this selection.")
    else:
        with st.container(border=True):
            st.markdown(f"## Overall verified accuracy: {s['verified_accuracy']:.2f}%")
            st.caption(f"{s['correct']} correct / {verified} verified predictions")
        a = st.columns(4)
        a[0].metric("Top-1 accuracy", _pct(m.get("top1_accuracy")))
        a[1].metric("Top-3 accuracy", _pct(m.get("top3_accuracy")))
        a[2].metric("Precision (macro)", _pct(m.get("precision_macro")))
        a[3].metric("Recall (macro)", _pct(m.get("recall_macro")))
        b = st.columns(4)
        b[0].metric("F1 score (macro)", _pct(m.get("f1_macro")))
        b[1].metric("F1 score (weighted)", _pct(m.get("f1_weighted")))
        b[2].metric("Precision (weighted)", _pct(m.get("precision_weighted")))
        b[3].metric("Recall (weighted)", _pct(m.get("recall_weighted")))
    c = st.columns(4)
    c[0].metric("Total correct", s["correct"])
    c[1].metric("Total incorrect", s["incorrect"])
    c[2].metric("Ground Truth coverage", _pct(verified / s["processed"] * 100 if s["processed"] else None),
                help="Share of successfully processed images that have verified Ground Truth.")
    c[3].metric("Average model confidence (not accuracy)",
                _pct(m.get("avg_confidence")) if m.get("detected_images") else "—")

    g1, g2 = st.columns(2)
    with g1:
        counts = s["status_counts"]
        order = [k for k in det.ALL_STATUSES if counts.get(k)]
        fig = go.Figure(go.Bar(
            x=[counts[k] for k in order], y=[f"{det.STATUS_STYLE[k]['icon']} {k}" for k in order], orientation="h",
            marker=dict(color=[det.STATUS_STYLE[k]["color"] for k in order], cornerradius=4),
            text=[counts[k] for k in order], textposition="outside",
            hovertemplate="%{y}: %{x} images<extra></extra>"))
        _plot_layout(fig, 300, title="Images by verification status", yaxis=dict(autorange="reversed"), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with g2:
        ver = [r for r in rows if r["status"] in (det.CORRECT, det.INCORRECT) and r.get("confidence")
               and str(r.get("predicted_brand") or "").upper() != "NO DETECTION"]
        if ver:
            fig = go.Figure()
            for st_, name in ((det.CORRECT, "Correct"), (det.INCORRECT, "Incorrect")):
                vals = [float(r["confidence"]) * 100 for r in ver if r["status"] == st_]
                fig.add_trace(go.Histogram(x=vals, name=name, xbins=dict(start=0, end=100, size=5),
                                           marker=dict(color=det.STATUS_STYLE[st_]["color"]),
                                           hovertemplate=f"{name}: %{{y}} images at %{{x}}% confidence<extra></extra>"))
            _plot_layout(fig, 300, title="Model confidence of verified predictions (confidence ≠ accuracy)",
                         barmode="group", bargap=0.15, xaxis_title="Model confidence (%)", yaxis_title="Images",
                         legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
            st.plotly_chart(fig, width="stretch")
            hi_wrong = sum(1 for r in ver if r["status"] == det.INCORRECT and float(r["confidence"]) >= 0.9)
            if hi_wrong:
                st.caption(f"{hi_wrong} incorrect prediction(s) had ≥ 90% confidence - high confidence does not "
                           "guarantee a correct brand.")
        else:
            st.info("Confidence-vs-correctness chart appears once detected images are verified.")

    bw = pd.DataFrame(m.get("brand_wise") or [])
    st.subheader("Brand-wise accuracy")
    if bw.empty:
        st.info("No verified brands yet.")
    else:
        top = bw.sort_values(["Total Images", "Brand Name"], ascending=[False, True]).head(30)
        top = top.sort_values("Accuracy (%)")
        fig = go.Figure(go.Bar(
            x=top["Accuracy (%)"], y=top["Brand Name"], orientation="h",
            marker=dict(color=BLUE, cornerradius=4),
            customdata=top[["Correct", "Total Images"]].values,
            hovertemplate="%{y}: %{x:.1f}% (%{customdata[0]} of %{customdata[1]} correct)<extra></extra>"))
        _plot_layout(fig, max(300, 22 * len(top) + 80),
                     title=f"Verified accuracy per brand (top {len(top)} by image count)",
                     xaxis=dict(range=[0, 105], title="Accuracy (%)"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(bw, width="stretch", height=300)

    st.subheader("Category-wise accuracy")
    cw = pd.DataFrame(m.get("category_wise") or [])
    if cw.empty:
        st.info("No verified categories. The model does not output a category, so category accuracy needs a "
                "Category entered in verification or a Category column in your Ground Truth sheet.")
    else:
        st.dataframe(cw, width="stretch")

    st.subheader("Confusion matrix")
    labels = m.get("confusion_matrix_labels") or []
    if not labels:
        st.info("Available once images have verified Ground Truth.")
    else:
        cm = pd.DataFrame(m["confusion_matrix"], index=labels, columns=labels)
        if len(labels) > 30:
            involved = sorted(set(cm.index[(cm.sum(axis=1) - pd.Series(cm.values.diagonal(), index=cm.index)) > 0])
                              | set(cm.columns[(cm.sum(axis=0) - pd.Series(cm.values.diagonal(), index=cm.columns)) > 0]))
            involved = involved[:30] if involved else labels[:30]
            cm = cm.loc[[l for l in involved if l in cm.index], [l for l in involved if l in cm.columns]]
            st.caption(f"{len(labels)} labels in total - showing the {len(cm)} involved in errors. "
                       "The full matrix is in the Excel export.")
        fig = go.Figure(go.Heatmap(
            z=cm.values, x=cm.columns, y=cm.index, colorscale=[[0, "#f4f8fe"], [1, "#0e3d7e"]],
            hovertemplate="Actual %{y} → Predicted %{x}: %{z}<extra></extra>", showscale=True))
        _plot_layout(fig, max(380, 20 * len(cm) + 120), xaxis_title="Predicted", yaxis_title="Actual",
                     yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")


# ============================================================ tab: export
def _tab_export() -> None:
    scope, run_id = _scope_picker("det_scope_export")
    if scope == "run" and not run_id:
        st.info("No detection runs yet.")
        return
    rows = _current_rows(scope, run_id)
    s = det.summarize(rows)
    run = _store().get_run(run_id) if run_id else {"run_uid": "ALL_IMAGES", "model_version": "multiple runs"}
    low = float(st.session_state["config"].get("confidence_medium", 0.70))
    frames = det.build_report_frames(rows, s, run or {}, audit=_store().get_audit_log(), low_conf=low)
    st.caption(f"{len(rows)} images · low-confidence threshold {low:.0%} · sheets: " + ", ".join(frames))
    uid = (run or {}).get("run_uid", "run")
    c = st.columns(3)
    c[0].download_button("⬇️ Excel report (all sheets)", det.excel_bytes(frames),
                         file_name=f"Detection_Accuracy_{uid}.xlsx",
                         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
    c[1].download_button("⬇️ Image results CSV", frames["Image Results"].to_csv(index=False).encode("utf-8-sig"),
                         file_name=f"Image_Results_{uid}.csv", mime="text/csv")
    c[2].download_button("⬇️ All reports as CSV (zip)", det.csv_zip_bytes(frames),
                         file_name=f"Detection_Reports_{uid}.zip", mime="application/zip")
    if st.button("💾 Also save reports to the output folder", key="det_save_out"):
        paths = det.save_reports(frames, get_output_base_dir(st.session_state["config"]), uid)
        st.success(f"Saved to {paths['folder']}")
    with st.expander("Preview: image results"):
        st.dataframe(frames["Image Results"], width="stretch", height=320)
    with st.expander("Preview: overall accuracy report"):
        st.dataframe(frames["Overall Accuracy"].astype({"Value": str}), width="stretch")


def _tab_audit() -> None:
    log = _store().get_audit_log()
    if not log:
        st.info("No Ground Truth changes yet.")
        return
    st.caption("Every creation, confirmation, correction and removal of verified Ground Truth (newest first).")
    st.dataframe(pd.DataFrame(log), width="stretch", height=480)


# ================================================================== render
def render() -> None:
    st.header("🔍 AI Image Detection & Accuracy Testing")
    st.caption("UPLOAD IMAGE → AI DETECTION → BRAND PREDICTION → CONFIDENCE SCORE → GROUND TRUTH VERIFICATION → "
               "CORRECT/INCORRECT RESULT → ACCURACY REPORT")
    with st.sidebar:
        st.divider()
        try:
            default_user = getpass.getuser()
        except Exception:
            default_user = ""
        st.session_state["det_user"] = st.text_input(
            "Verifier name (audit log)", value=st.session_state.get("det_user", default_user), key="det_user_input")
    adapter = _model_panel()
    tabs = st.tabs(["Upload & Detect", "Results & Verification", "Accuracy Report", "Export", "Audit History"])
    with tabs[0]:
        _tab_upload(adapter)
    with tabs[1]:
        _tab_results()
    with tabs[2]:
        _tab_accuracy()
    with tabs[3]:
        _tab_export()
    with tabs[4]:
        _tab_audit()
