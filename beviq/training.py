"""Train and validate YOLO models from approved annotations."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

from beviq.core.settings import workspace_dir
from beviq.data.store import AnnotationStore
from . import export as exporter

TARGETS = {
    "logo": {"label": "Logo detector (one class per brand)", "scheme": "brand",
             "categories": {"brand_symbol"}},
    "packaging": {"label": "Packaging detector (packaging types)", "scheme": "packaging_type",
                  "categories": {"packaging"}},
    "segmentation": {"label": "Logo segmentation (polygons, one class per brand)", "scheme": "brand",
                     "categories": {"brand_symbol"}, "seg": True},
}


def prepare(store: AnnotationStore, target: str, dataset_id: Optional[int] = None) -> dict:
    spec = TARGETS[target]
    out = workspace_dir() / "training" / f"{target}_{time.strftime('%Y%m%d_%H%M%S')}" / "data"
    report = exporter.export(store, out, "yolo_seg" if spec.get("seg") else "yolo_detect",
                             dataset_id=dataset_id, scheme=spec["scheme"], statuses={"approved"},
                             categories=spec["categories"], include_empty=False)
    if report["annotations"] < 10:
        raise ValueError(f"Only {report['annotations']} approved '{', '.join(spec['categories'])}' "
                         "annotations. Approve at least 10 (ideally 100+ per brand) before training.")
    return report


class Trainer:
    """Runs Ultralytics training in a background thread with per-epoch progress."""

    def __init__(self, data_yaml: str, base_model: str, epochs: int = 50, imgsz: int = 640,
                 device: str = "cpu", on_epoch: Callable[[int, int, dict], None] = lambda *a: None,
                 on_done: Callable[[dict], None] = lambda r: None, segmentation: bool = False):
        self.data_yaml, self.base_model = data_yaml, base_model
        self.epochs, self.imgsz, self.device = epochs, imgsz, device
        self.on_epoch, self.on_done = on_epoch, on_done
        self.segmentation = segmentation
        self.thread: Optional[threading.Thread] = None
        self.model = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        trainer = getattr(self.model, "trainer", None)
        if trainer is not None:
            trainer.stop = True   # Ultralytics checks this flag between epochs

    def _run(self):
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.base_model)

            def epoch_end(trainer):
                metrics = {k: float(v) for k, v in (trainer.metrics or {}).items()
                           if isinstance(v, (int, float))}
                self.on_epoch(min(trainer.epoch + 1, trainer.epochs), trainer.epochs, metrics)

            self.model.add_callback("on_fit_epoch_end", epoch_end)
            project = Path(self.data_yaml).parent.parent
            self.model.train(data=self.data_yaml, epochs=self.epochs, imgsz=self.imgsz, device=self.device,
                             project=str(project), name="run", exist_ok=True, verbose=False, plots=False)
            best = project / "run" / "weights" / "best.pt"
            self.on_done({"ok": True, "weights": str(best) if best.is_file() else "",
                          "metrics": validate(str(best), self.data_yaml, self.device) if best.is_file() else {}})
        except Exception as exc:
            self.on_done({"ok": False, "error": str(exc)})


def validate(weights: str, data_yaml: str, device: str = "cpu") -> dict:
    """Ultralytics validation: precision, recall, mAP50, mAP50-95 (+ mask metrics for seg)."""
    from ultralytics import YOLO
    result = YOLO(weights).val(data=data_yaml, device=device, verbose=False, plots=False)
    out = {"precision": float(result.box.mp), "recall": float(result.box.mr),
           "mAP50": float(result.box.map50), "mAP50-95": float(result.box.map)}
    p, r = out["precision"], out["recall"]
    out["F1"] = 2 * p * r / (p + r) if p + r else 0.0
    if getattr(result, "seg", None) is not None:
        out["mask_mAP50"] = float(result.seg.map50)
    return out
