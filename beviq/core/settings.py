"""Local application settings.

Settings live in ``beviq_settings.json`` next to the project.  Environment
variables override the file so tests and scripts can redirect output:

* ``BEVIQ_WORKSPACE`` - folder for backups, manifests, reports and outputs.
* ``BEVIQ_DATASET``   - dataset folder opened by default in the desktop app.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = PROJECT_ROOT / "beviq_settings.json"

DEFAULT_SETTINGS: Dict[str, Any] = {
    "workspace_dir": str(PROJECT_ROOT / "workspace"),
    "default_dataset_path": "",
    "crop_model_path": str(PROJECT_ROOT / "shape_detection_model_v8_30042026.pt"),
}


def load_settings() -> Dict[str, Any]:
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.is_file():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                settings.update(saved)
        except (OSError, ValueError):
            pass
    return settings


def save_settings(settings: Dict[str, Any]) -> None:
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def workspace_dir() -> Path:
    raw = os.environ.get("BEVIQ_WORKSPACE") or load_settings().get("workspace_dir")
    return Path(raw or DEFAULT_SETTINGS["workspace_dir"])


def default_dataset_path() -> Optional[Path]:
    """Return the configured default dataset folder, or None if unset/missing."""
    raw = os.environ.get("BEVIQ_DATASET") or load_settings().get("default_dataset_path")
    if not raw:
        return None
    path = Path(raw)
    return path if path.is_dir() else None


def crop_model_path() -> Path:
    return Path(load_settings().get("crop_model_path") or DEFAULT_SETTINGS["crop_model_path"])
