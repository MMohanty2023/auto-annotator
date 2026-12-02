"""Auto-annotation pipeline for one image, and the bulk engine with pause/resume/cancel.

Image -> preprocessing (EXIF, Unicode-safe read, downscale for OCR)
      -> packaging detection -> OCR -> brand-name matching -> logo detection
      -> brand assignment -> volume extraction -> optional SAM polygons
      -> validation -> stored as AI annotations (status 'pending').
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Optional

from beviq.core.image_io import read_image
from beviq.data.store import AnnotationStore, validate_coords
from . import text as text_ai
from . import vision

MODES = {
    "name_symbol": "Name + Symbol",
    "name": "Only Name",
    "symbol": "Only Symbol",
    "packaging": "Packaging",
    "all": "All categories",
}


@dataclass
class PipelineOptions:
    mode: str = "name_symbol"
    use_segmentation: bool = False      # SAM polygons for symbol + packaging
    extract_volume: bool = True
    ocr_fallbacks: bool = False         # extra preprocessing passes (slower)
    min_confidence: float = 0.0         # drop AI results below this
    folder_brand_hint: bool = True      # search logo references of the folder's brand first


def _norm_box(box, w, h):
    x1, y1, x2, y2 = box
    out = [max(0.0, min(1.0, x1 / w)), max(0.0, min(1.0, y1 / h)),
           max(0.0, min(1.0, x2 / w)), max(0.0, min(1.0, y2 / h))]
    return out


def _center_in(inner, outer) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def annotate_image(image_path: str, store: AnnotationStore, options: PipelineOptions,
                   folder: str = "") -> list[dict]:
    """Run the selected steps on one image and return annotation dicts (normalised)."""
    image = read_image(image_path)
    if image is None:
        raise ValueError("image could not be decoded")
    h, w = image.shape[:2]
    mode = options.mode
    want_name = mode in ("name_symbol", "name", "all")
    want_symbol = mode in ("name_symbol", "symbol", "all")
    want_pack = mode in ("packaging", "all")
    brands = store.brands.all(include_inactive=False)
    by_name = {}
    for b in brands:
        by_name[b["name"].lower()] = b
        for a in b["aliases"]:
            by_name[a.lower()] = b
    out: list[dict] = []

    packages = vision.detect_packaging(image) if want_pack else []

    ocr_items = []
    if want_name or (want_pack and options.extract_volume):
        ocr_items = text_ai.OCREngine().read(image, with_fallbacks=options.ocr_fallbacks)

    name_hits = text_ai.match_brands(ocr_items, brands, w, h) if want_name else []
    for hit in name_hits:
        out.append({"category": "brand_name", "shape": "bbox", "coords": _norm_box(hit["box"], w, h),
                    "brand_id": hit["brand_id"], "text": hit["text"], "confidence": hit["score"],
                    "method": "OCR + brand matching"})

    if want_symbol:
        folder_brand = by_name.get(folder.lower()) if (folder and options.folder_brand_hint) else None
        references = {b["id"]: store.brands.logos(b["id"]) for b in brands}
        references = {k: v for k, v in references.items() if v}
        candidates = [folder_brand["id"]] if folder_brand and folder_brand["id"] in references else None
        for logo in vision.detect_logos(image, by_name, references, candidates):
            brand_id = logo["brand_id"]
            method = logo["method"]
            # Same brand on the same pack: an unknown logo next to exactly one OCR
            # brand is given that brand (marked in 'method' so it can be reviewed).
            ocr_brands = {hn["brand_id"] for hn in name_hits}
            if brand_id is None and len(ocr_brands) == 1:
                brand_id = next(iter(ocr_brands))
                method += " + brand from OCR"
            out.append({"category": "brand_symbol", "shape": "bbox", "coords": _norm_box(logo["box"], w, h),
                        "brand_id": brand_id, "confidence": logo["confidence"], "method": method})

    volumes = text_ai.extract_volumes(ocr_items) if (options.extract_volume and ocr_items) else []
    for pack in packages:
        volume = next((v for v in volumes if _center_in(v["box"], pack["box"])), None)
        if volume is None and len(volumes) == 1 and len(packages) == 1:
            volume = volumes[0]
        brand_inside = next((hn["brand_id"] for hn in name_hits if _center_in(hn["box"], pack["box"])), None)
        out.append({"category": "packaging", "shape": "bbox", "coords": _norm_box(pack["box"], w, h),
                    "packaging": pack["packaging"], "volume_ml": volume["ml"] if volume else None,
                    "text": volume["text"] if volume else "", "brand_id": brand_inside,
                    "confidence": pack["confidence"], "method": pack["method"]})

    if options.use_segmentation:
        targets = [a for a in out if a["category"] in ("brand_symbol", "packaging")]
        pixel_boxes = [(a["coords"][0] * w, a["coords"][1] * h, a["coords"][2] * w, a["coords"][3] * h)
                       for a in targets]
        for ann, polygon in zip(targets, vision.segment_boxes(image, pixel_boxes)):
            if polygon:
                ann["shape"] = "polygon"
                ann["coords"] = [[max(0.0, min(1.0, x / w)), max(0.0, min(1.0, y / h))] for x, y in polygon]
                ann["method"] += " + SAM polygon"

    valid = []
    for ann in out:   # validation: never store impossible geometry
        if ann.get("confidence") is not None and ann["confidence"] < options.min_confidence:
            continue
        try:
            validate_coords(ann["shape"], ann["coords"])
        except ValueError:
            continue
        valid.append(ann)
    return valid


# ================================================================ bulk engine
@dataclass
class BulkJob:
    image_ids: list[int]
    options: PipelineOptions
    skip_annotated: bool = True
    dataset_id: Optional[int] = None
    batch_size: int = 16


class BulkAnnotator:
    """Runs the pipeline over many images in a background thread.

    pause()/resume()/cancel() are honoured between images. Failures are logged
    per image and never stop the run. Locked (manual/approved) annotations are
    never replaced.
    """

    def __init__(self, store: AnnotationStore, job: BulkJob,
                 on_progress: Callable[[int, int, str], None] = lambda *a: None,
                 on_log: Callable[[str], None] = lambda m: None,
                 on_done: Callable[[dict], None] = lambda r: None):
        self.store, self.job = store, job
        self.on_progress, self.on_log, self.on_done = on_progress, on_log, on_done
        self._pause = threading.Event()
        self._cancel = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def pause(self):
        self._pause.set()

    def resume(self):
        self._pause.clear()

    def cancel(self):
        self._cancel.set()
        self._pause.clear()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    def _run(self):
        job, store = self.job, self.store
        run_id = store.start_run("auto_annotation", job.dataset_id, MODES.get(job.options.mode, job.options.mode),
                                 models=_models_summary(job.options), settings=job.options.__dict__,
                                 total=len(job.image_ids))
        done = failed = created = skipped = 0
        errors = []
        started = time.time()
        status = "completed"
        try:
            for index, image_id in enumerate(job.image_ids, 1):
                while self._pause.is_set() and not self._cancel.is_set():
                    time.sleep(0.2)
                if self._cancel.is_set():
                    status = "cancelled"
                    self.on_log("Cancelled by user.")
                    break
                image = store.image(image_id)
                if image is None:
                    continue
                name = image["path"].rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
                if job.skip_annotated and image["status"] in ("annotated", "reviewed"):
                    skipped += 1
                    self.on_progress(index, len(job.image_ids), f"skipped {name}")
                    continue
                try:
                    anns = annotate_image(image["path"], store, job.options, image["folder"])
                    created += store.replace_ai_annotations(image_id, anns)
                    if not anns:
                        store.refresh_image_status(image_id)
                    done += 1
                    self.on_log(f"{name}: {len(anns)} annotation(s)")
                except Exception as exc:
                    failed += 1
                    store.set_image_status(image_id, "failed", str(exc))
                    errors.append(f"{image['path']}: {exc}")
                    self.on_log(f"FAILED {name}: {exc}")
                    if len(errors) <= 3:
                        self.on_log(traceback.format_exc(limit=2))
                elapsed = time.time() - started
                self.on_progress(index, len(job.image_ids),
                                 f"{name} | {index / elapsed:.2f} img/s" if elapsed > 0 else name)
        except Exception as exc:
            status = "failed"
            errors.append(f"run aborted: {exc}")
            self.on_log(traceback.format_exc())
        store.finish_run(run_id, status, succeeded=done, failed=failed, annotations=created,
                         error_report="\n".join(errors))
        self.on_done({"run_id": run_id, "status": status, "succeeded": done, "failed": failed,
                      "skipped": skipped, "annotations": created, "errors": errors,
                      "seconds": time.time() - started})


def _models_summary(options: PipelineOptions) -> str:
    from .models import model_config, role_status
    cfg = model_config()
    parts = []
    for role in ("logo", "packaging", "segmentation"):
        state = role_status(role)["state"]
        parts.append(f"{role}={cfg[role].get('path') or '-'} [{state}]")
    parts.append("ocr=EasyOCR")
    return "; ".join(parts)
