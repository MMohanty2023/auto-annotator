"""Application configuration and default settings for Brand Accuracy Platform."""

from __future__ import annotations

import json
import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APP_ROOT.parent
CONFIG_FILE = APP_ROOT / "config" / "user_config.json"
DB_PATH = APP_ROOT / "database" / "brand_accuracy.db"
LOGS_DIR = APP_ROOT / "logs"
OUTPUTS_DIR = APP_ROOT / "outputs"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

DEFAULT_DESKTOP_OUTPUT_DIR = Path.home() / "Desktop" / "Brand_Model_Accuracy_Report"

DEFAULT_CONFIG = {
    "desktop_output_dir": str(DEFAULT_DESKTOP_OUTPUT_DIR),
    "confidence_high": 0.90,
    "confidence_medium": 0.70,
    "fuzzy_match_threshold": 82,
    "auto_normalize_brands": True,
    "batch_size": 16,
    "blur_threshold": 100.0,
    "min_resolution_w": 200,
    "min_resolution_h": 200,
    "brightness_low": 40.0,
    "brightness_high": 220.0,
    "contrast_low": 25.0,
    "local_only_mode": True,
    "model_config": {
        "backend": "Not Connected",
        "model_path": "",
        "api_endpoint": "",
        "model_version": "v1.0",
        "classes_path": "",
        "input_width": 640,
        "input_height": 640,
        "batch_size": 1,
        "confidence_threshold": 0.50,
        "force_input_size": False,
        "preprocessing": "RGB Resize",
        "output_format": "auto",
    },
}


def load_config() -> dict:
    """Load persisted user configuration merged with defaults."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if CONFIG_FILE.is_file():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            for k, v in saved.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except Exception:
            pass
    return cfg


def save_config(cfg: dict) -> None:
    """Persist user configuration to disk."""
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def get_output_base_dir(cfg: dict | None = None) -> Path:
    """Return configured output directory, creating it if needed."""
    cfg = cfg or load_config()
    raw = cfg.get("desktop_output_dir") or str(DEFAULT_DESKTOP_OUTPUT_DIR)
    p = Path(raw)
    try:
        p.mkdir(parents=True, exist_ok=True)
        return p
    except Exception:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        return OUTPUTS_DIR
