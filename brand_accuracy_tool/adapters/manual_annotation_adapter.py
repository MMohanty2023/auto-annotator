"""Adapter wrapping the existing PyQt5 Manual Annotation & Reference Transfer code."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from config.settings import WORKSPACE_ROOT

if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))


class ManualAnnotationAdapter:
    """Integrates Annotation.py and annotation_core.py without modifying originals."""

    def __init__(self):
        self._core = None

    def _get_core(self):
        if self._core is None:
            self._core = importlib.import_module("annotation_core")
        return self._core

    def launch_legacy_gui(self, entry_script: str = "Annotation.py") -> Tuple[bool, str]:
        """Launch the existing PyQt5 manual annotation tool in a separate process."""
        script_path = WORKSPACE_ROOT / entry_script
        if not script_path.is_file():
            return False, f"Script not found: {script_path}"
        try:
            subprocess.Popen(
                [sys.executable, str(script_path)],
                cwd=str(WORKSPACE_ROOT),
            )
            return True, f"Launched {entry_script} in a separate window."
        except Exception as exc:
            return False, f"Failed to launch {entry_script}: {exc}"

    def load_yolo_txt_boxes(self, image_path: str | Path, txt_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
        """Read normalized YOLO .txt annotations into pixel-space boxes."""
        img_p = Path(image_path)
        lbl_p = Path(txt_path) if txt_path else img_p.with_suffix(".txt")
        if not lbl_p.is_file():
            return []
        img = cv2.imread(str(img_p))
        if img is None:
            return []
        h, w = img.shape[:2]
        boxes = []
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = parts[0]
            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            x2 = (xc + bw / 2.0) * w
            y2 = (yc + bh / 2.0) * h
            boxes.append({
                "class": cls_id,
                "x1": max(0.0, x1),
                "y1": max(0.0, y1),
                "x2": min(float(w), x2),
                "y2": min(float(h), y2),
            })
        return boxes

    def save_yolo_txt_boxes(
        self,
        annotations: List[Dict[str, Any]],
        image_width: int,
        image_height: int,
        output_txt_path: str | Path,
        output_class_id: str = "0",
    ) -> str:
        """Serialize boxes using annotation_core.annotations_to_yolo_label_text."""
        core = self._get_core()
        text = core.annotations_to_yolo_label_text(
            annotations, image_width, image_height, output_class_id=output_class_id
        )
        out_p = Path(output_txt_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
        return str(out_p)

    def prepare_reference_boxes(self, annotations: List[Dict[str, Any]], mode: str = "Name + Symbol") -> List[Dict[str, Any]]:
        """Delegate to annotation_core.annotations_for_mode."""
        core = self._get_core()
        return core.annotations_for_mode(annotations, mode)

    def transfer_reference_to_target(
        self,
        reference_image: str | Path,
        target_image: str | Path,
        reference_annotations: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], float, str]:
        """
        Delegate to annotation_core.transfer_annotations_by_visual_alignment
        for reference-guided annotation suggestions.
        """
        core = self._get_core()
        return core.transfer_annotations_by_visual_alignment(
            reference_image, target_image, reference_annotations
        )

    def draw_boxes_preview(
        self,
        image_path: str | Path,
        boxes: List[Dict[str, Any]],
        label_prefix: str = "",
        color: tuple[int, int, int] = (255, 165, 0),
    ):
        """Return RGB image array with boxes drawn for Streamlit display."""
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        for idx, b in enumerate(boxes):
            x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            lbl = b.get("label") or f"{label_prefix}#{idx+1} (cls {b.get('class', '0')})".strip()
            cv2.putText(
                img, lbl, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA
            )
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
