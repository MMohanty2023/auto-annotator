"""Model configuration and honest status reporting.

Every role reports exactly what is available. Nothing is presented as trained
or working unless its weights exist and load.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from beviq.core.settings import PROJECT_ROOT, load_settings, save_settings

MODELS_DIR = PROJECT_ROOT / "models"

ROLES = {
    "logo": "Logo / symbol detector (YOLO, trained on your brands)",
    "packaging": "Packaging detector (YOLO)",
    "segmentation": "Segmentation (SAM, box prompts -> polygons)",
    "ocr": "OCR (EasyOCR)",
}

DEFAULTS = {
    "logo": {"path": "", "confidence": 0.35},
    "packaging": {"path": str(MODELS_DIR / "yolo11n.pt"), "confidence": 0.35},
    "segmentation": {"path": str(MODELS_DIR / "mobile_sam.pt"), "confidence": 0.0},
    "ocr": {"languages": ["en"], "gpu": False, "confidence": 0.25, "match_threshold": 80},
    "device": "cpu",
}

_cache: dict = {}
_cache_lock = threading.Lock()


def model_config() -> dict:
    saved = load_settings().get("models", {})
    config = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for role, value in saved.items():
        if isinstance(value, dict) and isinstance(config.get(role), dict):
            config[role].update(value)
        else:
            config[role] = value
    return config


def save_model_config(config: dict) -> None:
    settings = load_settings()
    settings["models"] = config
    save_settings(settings)


def device() -> str:
    wanted = model_config().get("device", "cpu")
    if wanted == "cuda":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return "cpu"


def gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_yolo(path: str):
    with _cache_lock:
        if path not in _cache:
            from ultralytics import YOLO
            _cache[path] = YOLO(path)
        return _cache[path]


def load_sam(path: str):
    with _cache_lock:
        key = "sam:" + path
        if key not in _cache:
            from ultralytics import SAM
            _cache[key] = SAM(path)
        return _cache[key]


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def class_names(model) -> dict:
    names = model.names
    return names if isinstance(names, dict) else dict(enumerate(names))


def is_general_coco(names: dict) -> bool:
    values = {str(v).lower() for v in names.values()}
    return "person" in values and "bottle" in values


def role_status(role: str) -> dict:
    """{'state': available|not_configured|missing|not_downloaded|error, 'detail': str}."""
    cfg = model_config()
    if role == "ocr":
        try:
            import easyocr  # noqa: F401
            return {"state": "available", "detail": "EasyOCR installed "
                    "(first use downloads its text models, about 100 MB)"}
        except Exception as exc:
            return {"state": "error", "detail": f"EasyOCR not installed: {exc}"}
    path = str(cfg[role].get("path", "")).strip()
    if not path:
        hint = ("No logo model configured. Train one on your approved annotations "
                "(Model Configuration > Train), or select existing weights. Until then "
                "symbol detection uses the brand logo reference images (needs review).")
        return {"state": "not_configured", "detail": hint if role == "logo" else "Not configured"}
    if not Path(path).is_file():
        if role == "segmentation":
            return {"state": "not_downloaded",
                    "detail": f"{Path(path).name} not downloaded yet (about 40 MB). "
                              "Click 'Download / check' to get it."}
        return {"state": "missing", "detail": f"File not found: {path}"}
    if role == "segmentation":
        return {"state": "available", "detail": f"{Path(path).name} (Segment Anything, box prompts)"}
    try:
        names = class_names(load_yolo(path))
    except Exception as exc:
        return {"state": "error", "detail": f"Could not load: {exc}"}
    preview = ", ".join(str(n) for n in list(names.values())[:6])
    if role == "packaging" and is_general_coco(names):
        return {"state": "available", "detail": "General pretrained model: detects bottle and "
                "cup (used for bottles and cans). Train a packaging model for cartons/boxes."}
    return {"state": "available", "detail": f"{Path(path).name}: {len(names)} classes ({preview}...)"}


def download_segmentation_model() -> str:
    """Download MobileSAM weights through Ultralytics into models/."""
    MODELS_DIR.mkdir(exist_ok=True)
    target = MODELS_DIR / "mobile_sam.pt"
    if not target.is_file():
        import os
        cwd = os.getcwd()
        try:
            os.chdir(MODELS_DIR)
            from ultralytics import SAM
            SAM("mobile_sam.pt")
        finally:
            os.chdir(cwd)
    if not target.is_file():
        raise RuntimeError("MobileSAM download failed (check the internet connection)")
    return str(target)
