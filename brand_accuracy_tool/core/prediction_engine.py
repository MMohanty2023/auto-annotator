"""Batch prediction engine with error isolation, incremental saving, and cancel support."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config.settings import LOGS_DIR


def _get_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("brand_accuracy_engine")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(LOGS_DIR / "accuracy_engine.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger


def run_accuracy_test_batch(
    records: List[Dict[str, Any]],
    model_adapter,
    model_version: str = "v1.0",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    """
    Run the connected model adapter on all selected image records.
    If an image fails, logs the error and continues processing remaining images.
    """
    logger = _get_logger()
    results: List[Dict[str, Any]] = []
    total = len(records)

    for idx, rec in enumerate(records, 1):
        if cancel_check and cancel_check():
            logger.warning("Testing cancelled by user at image %d/%d", idx, total)
            break

        img_path = rec["image_path"]
        row = dict(rec)
        try:
            pred = model_adapter.predict(img_path)
            row.update({
                "predicted_brand": pred.get("predicted_brand") or "",
                "predicted_brand_id": pred.get("predicted_brand_id") or "",
                "predicted_category": pred.get("predicted_category") or "",
                "predicted_logo": pred.get("predicted_logo") or "",
                "predicted_symbol": pred.get("predicted_symbol") or "",
                "confidence": pred.get("confidence"),
                "top3_predictions": pred.get("top3_predictions") or [],
                "bbox": pred.get("bbox"),
                "processing_time_ms": pred.get("processing_time_ms"),
                "model_version": model_version,
                "annotation_status": "Model Predicted" if not pred.get("error") else "Prediction Error",
                "error_message": pred.get("error") or "",
            })
        except Exception as exc:
            logger.exception("Prediction failed on %s: %s", img_path, exc)
            row.update({
                "predicted_brand": "",
                "predicted_brand_id": "",
                "predicted_category": "",
                "predicted_logo": "",
                "predicted_symbol": "",
                "confidence": None,
                "top3_predictions": [],
                "bbox": None,
                "processing_time_ms": 0.0,
                "model_version": model_version,
                "annotation_status": "Prediction Error",
                "error_message": str(exc),
            })

        results.append(row)
        if progress_cb:
            progress_cb(idx, total, Path(img_path).name)

    return results
