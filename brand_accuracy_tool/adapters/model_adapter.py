"""Unified Model Adapter Interface supporting YOLO (.pt), ONNX, PyTorch, TensorFlow, REST API, OCR, and Precomputed CSV."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd


class BaseModelAdapter(ABC):
    """Abstract base adapter for all brand recognition models."""

    backend_name: str = "Base"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.connected = False
        self.status_message = "MODEL NOT CONNECTED"
        self.class_names: Dict[int, str] = {}

    @abstractmethod
    def load(self) -> tuple[bool, str]:
        ...

    @abstractmethod
    def predict(self, image_path: str | Path) -> Dict[str, Any]:
        ...

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "connected": self.connected,
            "status": self.status_message,
            "model_path": self.config.get("model_path", ""),
            "model_version": self.config.get("model_version", "v1.0"),
            "num_classes": len(self.class_names),
        }

    def get_capabilities(self) -> Dict[str, bool]:
        """
        Which output fields this backend genuinely produces. The UI shows
        'Not supported by model' for anything False instead of inventing values.
        """
        return {
            "brand_name": True,
            "brand_id": True,
            "product_name": False,
            "category": False,
            "logo": False,
            "symbol": False,
            "ocr_text": False,
            "top3": True,
            "bbox": False,
        }


class DisconnectedModelAdapter(BaseModelAdapter):
    """Explicitly represents an unconnected model (never generates dummy predictions)."""

    backend_name = "Not Connected"

    def load(self) -> tuple[bool, str]:
        self.connected = False
        self.status_message = "MODEL NOT CONNECTED"
        return False, self.status_message

    def predict(self, image_path: str | Path) -> Dict[str, Any]:
        return {
            "predicted_brand": None,
            "predicted_brand_id": None,
            "predicted_category": None,
            "predicted_logo": None,
            "predicted_symbol": None,
            "confidence": None,
            "top3_predictions": [],
            "bbox": None,
            "raw_detections": [],
            "class_names": {},
            "processing_time_ms": 0.0,
            "error": "MODEL NOT CONNECTED",
        }


class YOLOModelAdapter(BaseModelAdapter):
    """Adapter for Ultralytics YOLO (.pt) models (e.g. best.pt)."""

    backend_name = "YOLO (Ultralytics .pt)"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model = None

    def load(self) -> tuple[bool, str]:
        model_path = Path(self.config.get("model_path", ""))
        if not model_path.is_file():
            self.connected = False
            self.status_message = f"MODEL NOT CONNECTED: File not found ({model_path})"
            return False, self.status_message
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(model_path))
            names = getattr(self.model, "names", {})
            self.class_names = names if isinstance(names, dict) else dict(enumerate(names))
            self.connected = True
            self.status_message = f"Connected to {model_path.name} ({len(self.class_names)} classes)"
            return True, self.status_message
        except Exception as exc:
            self.connected = False
            self.status_message = f"MODEL NOT CONNECTED: {exc}"
            return False, self.status_message

    def get_capabilities(self) -> Dict[str, bool]:
        caps = super().get_capabilities()
        caps["bbox"] = True
        names = [str(n).lower() for n in self.class_names.values()]
        # Only claim logo/symbol support if the trained classes actually contain such labels.
        caps["logo"] = any("logo" in n for n in names)
        caps["symbol"] = any("symbol" in n for n in names)
        return caps

    @staticmethod
    def _read_image(image_path: str | Path):
        """Same decoding as the original pipeline (test.py): np.fromfile + cv2.imdecode (unicode-path safe)."""
        data = np.fromfile(str(image_path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            # Fallback for formats OpenCV cannot decode (e.g. some TIFF/WEBP variants).
            from PIL import Image
            with Image.open(str(image_path)) as pil:
                img = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        return img

    def predict(self, image_path: str | Path) -> Dict[str, Any]:
        if not self.connected or self.model is None:
            return DisconnectedModelAdapter(self.config).predict(image_path)
        started = time.perf_counter()
        # Original pipeline (test.py) uses CONFIDENCE = 0.50 and the model's own trained input size.
        conf_thresh = float(self.config.get("confidence_threshold", 0.50))
        predict_kwargs: Dict[str, Any] = {"conf": conf_thresh, "verbose": False}
        if self.config.get("force_input_size"):
            predict_kwargs["imgsz"] = int(self.config.get("input_width", 640))
        try:
            image = self._read_image(image_path)
            if image is None:
                raise ValueError("Could not read image")
            results = self.model.predict(source=image, **predict_kwargs)
            elapsed = (time.perf_counter() - started) * 1000.0
            res = results[0]
            raw_dets: List[Dict[str, Any]] = []
            # Classification model check (probs)
            if getattr(res, "probs", None) is not None and res.boxes is None:
                probs = res.probs
                top5_idx = probs.top5 if hasattr(probs, "top5") else [int(probs.top1)]
                top5_conf = probs.top5conf.tolist() if hasattr(probs, "top5conf") else [float(probs.top1conf)]
                top3 = [
                    {
                        "brand": self.class_names.get(int(idx), str(idx)),
                        "brand_id": str(idx),
                        "confidence": float(c),
                    }
                    for idx, c in list(zip(top5_idx, top5_conf))[:3]
                ]
                best = top3[0] if top3 else {"brand": "NO DETECTION", "brand_id": "", "confidence": 0.0}
                return {
                    "predicted_brand": best["brand"],
                    "predicted_brand_id": best["brand_id"],
                    "predicted_category": None,
                    "predicted_logo": None,
                    "predicted_symbol": None,
                    "confidence": best["confidence"],
                    "top3_predictions": top3,
                    "bbox": None,
                    "raw_detections": [],
                    "class_names": self.class_names,
                    "processing_time_ms": elapsed,
                    "error": None,
                }

            # Object detection model (boxes) — keep the highest-confidence box per class,
            # exactly like the original pipeline's detections_by_class logic.
            if res.boxes is not None:
                by_class: Dict[int, Dict[str, Any]] = {}
                for box in res.boxes:
                    cid = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    cname = str(self.class_names.get(cid, str(cid)))
                    prev = by_class.get(cid)
                    if prev is None or conf > prev["confidence"]:
                        by_class[cid] = {
                            "class_id": cid,
                            "class_name": cname,
                            "confidence": conf,
                            "box": xyxy,
                        }
                raw_dets = list(by_class.values())
            raw_dets.sort(key=lambda d: d["confidence"], reverse=True)
            if not raw_dets:
                return {
                    "predicted_brand": "NO DETECTION",
                    "predicted_brand_id": "",
                    "predicted_category": None,
                    "predicted_logo": None,
                    "predicted_symbol": None,
                    "confidence": 0.0,
                    "top3_predictions": [],
                    "bbox": None,
                    "raw_detections": [],
                    "class_names": self.class_names,
                    "processing_time_ms": elapsed,
                    "error": None,
                }
            best = raw_dets[0]
            top3 = [
                {"brand": d["class_name"], "brand_id": str(d["class_id"]), "confidence": d["confidence"]}
                for d in raw_dets[:3]
            ]
            logo_pred = next((d["class_name"] for d in raw_dets if "logo" in d["class_name"].lower()), None)
            sym_pred = next((d["class_name"] for d in raw_dets if "symbol" in d["class_name"].lower()), None)
            return {
                "predicted_brand": best["class_name"],
                "predicted_brand_id": str(best["class_id"]),
                "predicted_category": None,
                "predicted_logo": logo_pred,
                "predicted_symbol": sym_pred,
                "confidence": best["confidence"],
                "top3_predictions": top3,
                "bbox": best["box"],
                "raw_detections": raw_dets,
                "class_names": self.class_names,
                "processing_time_ms": elapsed,
                "error": None,
            }
        except Exception as exc:
            return {
                "predicted_brand": None,
                "predicted_brand_id": None,
                "predicted_category": None,
                "predicted_logo": None,
                "predicted_symbol": None,
                "confidence": None,
                "top3_predictions": [],
                "bbox": None,
                "raw_detections": [],
                "class_names": self.class_names,
                "processing_time_ms": (time.perf_counter() - started) * 1000.0,
                "error": str(exc),
            }


class ONNXModelAdapter(BaseModelAdapter):
    """Adapter for ONNX classification/inference models via onnxruntime."""

    backend_name = "ONNX Runtime (.onnx)"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.session = None
        self.input_name = None

    def load(self) -> tuple[bool, str]:
        model_path = Path(self.config.get("model_path", ""))
        if not model_path.is_file():
            self.connected = False
            self.status_message = f"MODEL NOT CONNECTED: File not found ({model_path})"
            return False, self.status_message
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            classes_path = self.config.get("classes_path", "")
            if classes_path and Path(classes_path).is_file():
                lines = [l.strip() for l in Path(classes_path).read_text(encoding="utf-8").splitlines() if l.strip()]
                self.class_names = dict(enumerate(lines))
            self.connected = True
            self.status_message = f"Connected to ONNX model {model_path.name}"
            return True, self.status_message
        except Exception as exc:
            self.connected = False
            self.status_message = f"MODEL NOT CONNECTED: {exc}"
            return False, self.status_message

    def predict(self, image_path: str | Path) -> Dict[str, Any]:
        if not self.connected or self.session is None:
            return DisconnectedModelAdapter(self.config).predict(image_path)
        started = time.perf_counter()
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                raise ValueError("Cannot decode image")
            w = int(self.config.get("input_width", 224))
            h = int(self.config.get("input_height", 224))
            rgb = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chw = np.transpose(rgb, (2, 0, 1))[None, ...]
            outputs = self.session.run(None, {self.input_name: chw})
            logits = np.squeeze(outputs[0])
            if logits.ndim == 1:
                exp = np.exp(logits - np.max(logits))
                probs = exp / np.sum(exp)
                top_idx = np.argsort(probs)[::-1][:3]
                top3 = [
                    {
                        "brand": self.class_names.get(int(i), str(int(i))),
                        "brand_id": str(int(i)),
                        "confidence": float(probs[i]),
                    }
                    for i in top_idx
                ]
                best = top3[0]
                return {
                    "predicted_brand": best["brand"],
                    "predicted_brand_id": best["brand_id"],
                    "predicted_category": None,
                    "predicted_logo": None,
                    "predicted_symbol": None,
                    "confidence": best["confidence"],
                    "top3_predictions": top3,
                    "bbox": None,
                    "raw_detections": [],
                    "class_names": self.class_names,
                    "processing_time_ms": (time.perf_counter() - started) * 1000.0,
                    "error": None,
                }
            raise ValueError(f"Unsupported ONNX output shape {logits.shape}")
        except Exception as exc:
            return {
                "predicted_brand": None, "predicted_brand_id": None,
                "predicted_category": None, "predicted_logo": None, "predicted_symbol": None,
                "confidence": None, "top3_predictions": [], "bbox": None, "raw_detections": [],
                "class_names": self.class_names,
                "processing_time_ms": (time.perf_counter() - started) * 1000.0,
                "error": str(exc),
            }


class RestAPIModelAdapter(BaseModelAdapter):
    """Adapter for local/custom REST API prediction endpoints."""

    backend_name = "REST API Endpoint"

    def load(self) -> tuple[bool, str]:
        endpoint = (self.config.get("api_endpoint") or "").strip()
        if not endpoint:
            self.connected = False
            self.status_message = "MODEL NOT CONNECTED: No API endpoint configured"
            return False, self.status_message
        self.connected = True
        self.status_message = f"Configured REST endpoint: {endpoint}"
        return True, self.status_message

    def predict(self, image_path: str | Path) -> Dict[str, Any]:
        if not self.connected:
            return DisconnectedModelAdapter(self.config).predict(image_path)
        import requests
        started = time.perf_counter()
        endpoint = self.config.get("api_endpoint", "").strip()
        try:
            with open(image_path, "rb") as f:
                resp = requests.post(endpoint, files={"file": f}, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return {
                "predicted_brand": data.get("predicted_brand") or data.get("brand"),
                "predicted_brand_id": str(data.get("predicted_brand_id", data.get("brand_id", ""))),
                "predicted_category": data.get("predicted_category") or data.get("category"),
                "predicted_logo": data.get("logo_prediction") or data.get("logo"),
                "predicted_symbol": data.get("symbol_prediction") or data.get("symbol"),
                "confidence": data.get("confidence"),
                "top3_predictions": data.get("top3_predictions", []),
                "bbox": data.get("bbox"),
                "raw_detections": data.get("detections", []),
                "class_names": {},
                "processing_time_ms": (time.perf_counter() - started) * 1000.0,
                "error": None,
            }
        except Exception as exc:
            return {
                "predicted_brand": None, "predicted_brand_id": None,
                "predicted_category": None, "predicted_logo": None, "predicted_symbol": None,
                "confidence": None, "top3_predictions": [], "bbox": None, "raw_detections": [],
                "class_names": {},
                "processing_time_ms": (time.perf_counter() - started) * 1000.0,
                "error": str(exc),
            }


class PrecomputedCSVModelAdapter(BaseModelAdapter):
    """
    Adapter for evaluating precomputed model prediction CSV/Excel files
    (e.g., Model_Name,Model_Path,Image,Folder,True_Bottle,Correct,Model_Class_ID,Predicted_Bottle,Confidence,X1,Y1,X2,Y2).
    """

    backend_name = "Precomputed Predictions (CSV/Excel)"

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._lookup_by_name: Dict[str, Dict[str, Any]] = {}

    def load(self) -> tuple[bool, str]:
        p = Path(self.config.get("model_path", ""))
        if not p.is_file():
            self.connected = False
            self.status_message = f"MODEL NOT CONNECTED: Prediction file not found ({p})"
            return False, self.status_message
        try:
            df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
            self._lookup_by_name.clear()
            for _, row in df.iterrows():
                img_key = str(row.get("Image") or row.get("image_name") or row.get("Image Name") or "").strip().lower()
                if not img_key:
                    continue
                pred_brand = row.get("Predicted_Bottle") or row.get("predicted_brand") or row.get("Predicted Brand")
                pred_brand = "" if pd.isna(pred_brand) else str(pred_brand).strip()
                conf_val = row.get("Confidence") if "Confidence" in row else row.get("confidence")
                conf = None if pd.isna(conf_val) else float(conf_val)
                cls_id = row.get("Model_Class_ID") if "Model_Class_ID" in row else row.get("predicted_brand_id")
                cls_id = "" if pd.isna(cls_id) else str(int(cls_id) if isinstance(cls_id, float) and cls_id.is_integer() else cls_id)
                bbox = None
                if all(c in row and not pd.isna(row[c]) for c in ("X1", "Y1", "X2", "Y2")):
                    bbox = [float(row["X1"]), float(row["Y1"]), float(row["X2"]), float(row["Y2"])]
                entry = {
                    "predicted_brand": pred_brand or "NO DETECTION",
                    "predicted_brand_id": cls_id,
                    "confidence": conf if conf is not None else 0.0,
                    "bbox": bbox,
                }
                # Keep highest confidence if multiple detections exist for same image
                prev = self._lookup_by_name.get(img_key)
                if prev is None or (entry["confidence"] > prev["confidence"]):
                    self._lookup_by_name[img_key] = entry
            self.connected = True
            self.status_message = f"Loaded {len(self._lookup_by_name)} image predictions from {p.name}"
            return True, self.status_message
        except Exception as exc:
            self.connected = False
            self.status_message = f"MODEL NOT CONNECTED: {exc}"
            return False, self.status_message

    def predict(self, image_path: str | Path) -> Dict[str, Any]:
        if not self.connected:
            return DisconnectedModelAdapter(self.config).predict(image_path)
        name_key = Path(image_path).name.strip().lower()
        hit = self._lookup_by_name.get(name_key)
        if not hit:
            return {
                "predicted_brand": None, "predicted_brand_id": None,
                "predicted_category": None, "predicted_logo": None, "predicted_symbol": None,
                "confidence": None, "top3_predictions": [], "bbox": None, "raw_detections": [],
                "class_names": {}, "processing_time_ms": 0.0,
                "error": "Image not found in precomputed predictions file",
            }
        return {
            "predicted_brand": hit["predicted_brand"],
            "predicted_brand_id": hit["predicted_brand_id"],
            "predicted_category": None,
            "predicted_logo": None,
            "predicted_symbol": None,
            "confidence": hit["confidence"],
            "top3_predictions": [
                {"brand": hit["predicted_brand"], "brand_id": hit["predicted_brand_id"], "confidence": hit["confidence"]}
            ] if hit["predicted_brand"] != "NO DETECTION" else [],
            "bbox": hit["bbox"],
            "raw_detections": [],
            "class_names": {},
            "processing_time_ms": 0.1,
            "error": None,
        }


def create_model_adapter(model_config: Dict[str, Any]) -> BaseModelAdapter:
    """Factory creating the appropriate model adapter from configuration."""
    backend = (model_config or {}).get("backend", "Not Connected")
    if backend == "YOLO (Ultralytics .pt)":
        return YOLOModelAdapter(model_config)
    if backend == "ONNX Runtime (.onnx)":
        return ONNXModelAdapter(model_config)
    if backend == "REST API Endpoint":
        return RestAPIModelAdapter(model_config)
    if backend == "Precomputed Predictions (CSV/Excel)":
        return PrecomputedCSVModelAdapter(model_config)
    return DisconnectedModelAdapter(model_config or {})
