"""Adapter wrapping the existing auto_annotate.py (Keyword/OCR v3) and YOLO auto-annotation logic."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from config.settings import WORKSPACE_ROOT

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


class AutoAnnotationAdapter:
    """Non-destructive adapter around auto_annotate.py and annotation_core.py."""

    def __init__(self):
        self._ocr_reader = None
        self._auto_mod = None
        self._core_mod = None

    def check_easyocr_status(self) -> tuple[bool, str]:
        try:
            import easyocr  # noqa: F401
            return True, "EasyOCR is available."
        except Exception as exc:
            return False, (
                f"EasyOCR is not installed in the current environment ({exc}). "
                "Install `easyocr` or use the YOLO Auto-Annotation mode."
            )

    def _load_auto_module(self):
        if self._auto_mod is None:
            self._auto_mod = importlib.import_module("auto_annotate")
        return self._auto_mod

    def _load_core_module(self):
        if self._core_mod is None:
            # Import annotation_core without launching PyQt UI
            self._core_mod = importlib.import_module("annotation_core")
        return self._core_mod

    def get_ocr_reader(self, languages: Optional[List[str]] = None, gpu: bool = False):
        if self._ocr_reader is None:
            import easyocr
            self._ocr_reader = easyocr.Reader(languages or ["en"], gpu=gpu)
        return self._ocr_reader

    def annotate_image_keyword_ocr(
        self,
        image_path: str | Path,
        keyword: str,
        class_id: int = 0,
        conf_threshold: float = 0.15,
        fallback_conf: float = 0.08,
        match_threshold: int = 70,
        partial_threshold: int = 65,
        use_fallbacks: bool = True,
        save_visual_dir: Optional[str | Path] = None,
        save_txt_dir: Optional[str | Path] = None,
        gpu: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the exact auto_annotate.py v3 pipeline on a single image without
        modifying or overwriting the original image.
        """
        started = time.perf_counter()
        img_path = Path(image_path)
        auto = self._load_auto_module()

        img = cv2.imread(str(img_path))
        if img is None:
            return {
                "image_path": str(img_path),
                "image_name": img_path.name,
                "keyword": keyword,
                "status": "ERROR",
                "error": "Cannot decode image",
                "boxes": [],
                "confidence": None,
                "matched_text": "",
                "used_variant": "",
                "annotated_image_path": "",
                "label_txt_path": "",
                "processing_time_ms": (time.perf_counter() - started) * 1000.0,
            }

        h, w = img.shape[:2]
        reader = self.get_ocr_reader(gpu=gpu)

        # Primary pass (exact logic from auto_annotate.py)
        items = auto.run_ocr(reader, img, conf_threshold, paragraph=False)
        items_para = auto.run_ocr(reader, img, conf_threshold, paragraph=True)
        seen_texts = {it["text"] for it in items}
        for it in items_para:
            if it["text"] not in seen_texts:
                items.append(it)
                seen_texts.add(it["text"])

        matches = auto.find_keyword(
            items, keyword, w, h,
            threshold=match_threshold,
            partial_threshold=partial_threshold,
        )
        used_variant = "original"

        if not matches and use_fallbacks:
            for variant_label, variant_img in auto.preprocess_variants(img):
                vh, vw = variant_img.shape[:2]
                v_items = auto.run_ocr(reader, variant_img, fallback_conf, paragraph=False)
                v_para = auto.run_ocr(reader, variant_img, fallback_conf, paragraph=True)
                seen_v = {it["text"] for it in v_items}
                for it in v_para:
                    if it["text"] not in seen_v:
                        v_items.append(it)
                        seen_v.add(it["text"])
                if vw != w or vh != h:
                    auto.scale_boxes(v_items, w / vw, h / vh)
                v_matches = auto.find_keyword(
                    v_items,
                    keyword,
                    w,
                    h,
                    threshold=match_threshold - 5,
                    partial_threshold=partial_threshold - 5,
                )
                if v_matches:
                    matches = v_matches
                    used_variant = variant_label
                    break

        visual_img = img.copy()
        boxes_out: List[Dict[str, Any]] = []
        yolo_lines: List[str] = []
        best_score = 0.0
        matched_text = ""

        if matches:
            for m in matches:
                x1, y1, x2, y2 = auto.clamp_box(m["box"], w, h)
                if x2 <= x1 or y2 <= y1:
                    continue
                sc = float(m["score"])
                if sc > best_score:
                    best_score = sc
                    matched_text = m.get("matched_text", "")
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                cx = (x1 + (x2 - x1) / 2.0) / w
                cy = (y1 + (y2 - y1) / 2.0) / h
                yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                boxes_out.append({
                    "class": str(class_id),
                    "label": keyword,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "confidence": sc / 100.0,
                    "score_pct": sc,
                    "matched_text": m.get("matched_text", ""),
                })
                auto.draw_box(visual_img, (x1, y1, x2, y2), keyword, sc)

        status_text = "FOUND" if boxes_out else "NOT FOUND"

        annotated_image_path = ""
        if save_visual_dir:
            vis_dir = Path(save_visual_dir)
            vis_dir.mkdir(parents=True, exist_ok=True)
            vis_path = vis_dir / f"{img_path.stem}_annotated.jpg"
            header_h = 55
            canvas = cv2.copyMakeBorder(
                visual_img, header_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)
            )
            header_label = f"KEYWORD: {keyword} | {status_text}"
            cv2.putText(
                canvas,
                header_label,
                (12, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0) if boxes_out else (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(vis_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            annotated_image_path = str(vis_path)

        label_txt_path = ""
        if save_txt_dir:
            txt_dir = Path(save_txt_dir)
            txt_dir.mkdir(parents=True, exist_ok=True)
            txt_path = txt_dir / f"{img_path.stem}.txt"
            txt_path.write_text("\n".join(yolo_lines), encoding="utf-8")
            label_txt_path = str(txt_path)

        return {
            "image_path": str(img_path),
            "image_name": img_path.name,
            "keyword": keyword,
            "predicted_brand": keyword if boxes_out else "NO DETECTION",
            "brand_id": str(class_id) if boxes_out else "",
            "status": status_text,
            "boxes": boxes_out,
            "confidence": (best_score / 100.0) if boxes_out else 0.0,
            "matched_text": matched_text,
            "used_variant": used_variant,
            "annotated_image_path": annotated_image_path,
            "label_txt_path": label_txt_path,
            "processing_time_ms": (time.perf_counter() - started) * 1000.0,
        }

    def annotate_image_yolo_model(
        self,
        image_path: str | Path,
        model_adapter,
        mode: str = "name_symbol",
        conf_threshold: float = 0.25,
        save_visual_dir: Optional[str | Path] = None,
        save_txt_dir: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """
        Run YOLO model auto-annotation using annotation_core.filter_detections and
        detection_to_yolo_line, saving outputs separately without overwriting originals.
        """
        core = self._load_core_module()
        img_path = Path(image_path)
        pred = model_adapter.predict(img_path)
        if pred.get("error"):
            return {
                "image_path": str(img_path),
                "image_name": img_path.name,
                "status": "ERROR",
                "error": pred["error"],
                "boxes": [],
                "confidence": None,
                "predicted_brand": "",
                "brand_id": "",
                "annotated_image_path": "",
                "label_txt_path": "",
                "processing_time_ms": pred.get("processing_time_ms", 0.0),
            }

        raw_dets = pred.get("raw_detections", [])
        class_names = pred.get("class_names", {})
        if mode in {"name", "symbol", "name_symbol"} and class_names:
            filtered = core.filter_detections(
                [d for d in raw_dets if d.get("confidence", 0.0) >= conf_threshold],
                class_names,
                mode,
            )
            if not filtered and raw_dets:
                # Fallback to all detections above conf if class names are brand names
                filtered = [d for d in raw_dets if d.get("confidence", 0.0) >= conf_threshold]
        else:
            filtered = [d for d in raw_dets if d.get("confidence", 0.0) >= conf_threshold]

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2] if img is not None else (1, 1)
        visual_img = img.copy() if img is not None else None
        yolo_lines: List[str] = []
        boxes_out: List[Dict[str, Any]] = []

        for det in filtered:
            x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
            cid = det["class_id"]
            cname = det.get("class_name", str(cid))
            conf = float(det.get("confidence", 0.0))
            try:
                yolo_lines.append(core.detection_to_yolo_line(det, w, h, cid))
            except Exception:
                pass
            boxes_out.append({
                "class": str(cid),
                "label": cname,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "confidence": conf,
            })
            if visual_img is not None:
                cv2.rectangle(visual_img, (x1, y1), (x2, y2), (0, 200, 0), 3)
                cv2.putText(
                    visual_img,
                    f"{cname} {conf:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 200, 0),
                    2,
                    cv2.LINE_AA,
                )

        annotated_image_path = ""
        if save_visual_dir and visual_img is not None:
            vis_dir = Path(save_visual_dir)
            vis_dir.mkdir(parents=True, exist_ok=True)
            vis_path = vis_dir / f"{img_path.stem}_annotated.jpg"
            cv2.imwrite(str(vis_path), visual_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            annotated_image_path = str(vis_path)

        label_txt_path = ""
        if save_txt_dir:
            txt_dir = Path(save_txt_dir)
            txt_dir.mkdir(parents=True, exist_ok=True)
            txt_path = txt_dir / f"{img_path.stem}.txt"
            txt_path.write_text("\n".join(yolo_lines), encoding="utf-8")
            label_txt_path = str(txt_path)

        return {
            "image_path": str(img_path),
            "image_name": img_path.name,
            "predicted_brand": pred.get("predicted_brand") or "NO DETECTION",
            "brand_id": pred.get("predicted_brand_id") or "",
            "logo_symbol": pred.get("predicted_logo") or pred.get("predicted_symbol") or "",
            "confidence": pred.get("confidence"),
            "status": "FOUND" if boxes_out else "NO DETECTION",
            "boxes": boxes_out,
            "annotated_image_path": annotated_image_path,
            "label_txt_path": label_txt_path,
            "processing_time_ms": pred.get("processing_time_ms", 0.0),
        }
