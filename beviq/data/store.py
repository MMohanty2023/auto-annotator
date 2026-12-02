"""Datasets, images, annotations, review status, history and processing runs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

from beviq.core.image_io import IMAGE_EXTENSIONS
from .brands import BrandRepository
from .db import Database, now

CATEGORIES = ["brand_name", "brand_symbol", "packaging"]
CATEGORY_LABELS = {"brand_name": "Brand Name", "brand_symbol": "Brand Symbol",
                   "packaging": "Packaging", "unspecified": "Unspecified (imported)"}
PACKAGING_TYPES = [
    "plastic_bottle", "glass_bottle", "aluminium_can", "juice_carton", "milk_carton",
    "beverage_box", "water_bottle", "energy_drink_can", "beer_bottle", "beer_can",
    "wine_bottle", "spirits_bottle", "other",
]
STATUSES = ["pending", "approved", "rejected"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return im.size


class AnnotationStore:
    def __init__(self, db: Database):
        self.db = db
        self.brands = BrandRepository(db)

    # ============================================================ datasets
    def datasets(self) -> list[dict]:
        return [dict(r) for r in self.db.query("SELECT * FROM datasets ORDER BY id")]

    def dataset(self, dataset_id: int) -> Optional[dict]:
        row = self.db.one("SELECT * FROM datasets WHERE id=?", (dataset_id,))
        return dict(row) if row else None

    def import_dataset(self, root: str | Path, import_labels: bool = True,
                       create_brands_from_folders: bool = True, progress=None) -> dict:
        """Register a dataset folder (read-only). Existing YOLO labels -> 'imported', pending.

        Folder layout: <root>/<brand folder>/<images + .txt labels>. The brand of
        imported boxes is the folder's brand; their category is 'unspecified'
        because old labels do not say whether a box is a name, symbol or package.
        """
        root = Path(root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        row = self.db.one("SELECT id FROM datasets WHERE root=?", (str(root),))
        dataset_id = row["id"] if row else self.db.execute(
            "INSERT INTO datasets(name, root, created_at) VALUES (?,?,?)",
            (root.name, str(root), now())).lastrowid
        files = sorted(p for p in root.rglob("*")
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                       and not any(part.startswith((".", "_")) for part in p.relative_to(root).parts))
        added = labels = 0
        for index, path in enumerate(files, 1):
            if progress:
                progress(index, len(files), path.name)
            if self.db.one("SELECT id FROM images WHERE path=?", (str(path),)):
                continue
            folder = path.parent.name if path.parent != root else ""
            try:
                width, height = _image_size(path)
                error = ""
            except Exception as exc:  # unreadable image is recorded, not fatal
                width = height = 0
                error = f"unreadable: {exc}"
            image_id = self.db.execute(
                "INSERT INTO images(dataset_id, path, folder, sha256, width, height, status, error, updated_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (dataset_id, str(path), folder, _sha256(path), width, height,
                 "failed" if error else "unannotated", error, now())).lastrowid
            added += 1
            if create_brands_from_folders and folder:
                self.brands.ensure(folder)
            label = path.with_suffix(".txt")
            if import_labels and label.is_file() and not error:
                brand = self.brands.by_name(folder) if folder else None
                for parts in (l.split() for l in label.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    ann = _parse_yolo_line(parts)
                    if ann is None:
                        continue
                    shape, coords = ann
                    self.add_annotation(image_id, "unspecified", shape, coords,
                                        brand_id=brand["id"] if brand else None,
                                        source="imported", method="existing YOLO label",
                                        status="pending")
                    labels += 1
        return {"dataset_id": dataset_id, "images_added": added, "labels_imported": labels,
                "total_images": len(files)}

    def reimport_labels(self, dataset_id: int) -> dict:
        """Refresh 'imported' annotations from the YOLO .txt files (e.g. after using the Grid Tool).

        Only imported annotations that are still pending are replaced; reviewed,
        manual and AI annotations are untouched.
        """
        replaced = added = 0
        for image in self.images(dataset_id):
            for ann in self.annotations(image["id"], source="imported", status="pending"):
                self.db.execute("DELETE FROM annotations WHERE id=?", (ann["id"],))
                replaced += 1
            label = Path(image["path"]).with_suffix(".txt")
            if not label.is_file() or image["error"]:
                self.refresh_image_status(image["id"])
                continue
            brand = self.brands.by_name(image["folder"]) if image["folder"] else None
            reviewed = {(a["shape"], json.dumps(a["coords"])) for a in
                        self.annotations(image["id"], source="imported")}
            for parts in (l.split() for l in label.read_text(encoding="utf-8", errors="ignore").splitlines()):
                ann = _parse_yolo_line(parts)
                if ann is None or (ann[0], json.dumps(_round(ann[1]))) in reviewed:
                    continue
                self.add_annotation(image["id"], "unspecified", ann[0], ann[1],
                                    brand_id=brand["id"] if brand else None, source="imported",
                                    method="existing YOLO label", status="pending")
                added += 1
            self.refresh_image_status(image["id"])
        return {"removed_pending": replaced, "imported": added}

    def remove_dataset(self, dataset_id: int) -> None:
        """Forget a dataset in the database. Files on disk are never touched."""
        self.db.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))

    # ============================================================== images
    def images(self, dataset_id: int | None = None, status: str | None = None,
               brand_id: int | None = None, folder: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM images WHERE 1=1", []
        if dataset_id:
            sql += " AND dataset_id=?"; params.append(dataset_id)
        if status:
            sql += " AND status=?"; params.append(status)
        if folder:
            sql += " AND folder=?"; params.append(folder)
        if brand_id:
            sql += " AND id IN (SELECT image_id FROM annotations WHERE brand_id=?)"; params.append(brand_id)
        return [dict(r) for r in self.db.query(sql + " ORDER BY folder, path", params)]

    def image(self, image_id: int) -> Optional[dict]:
        row = self.db.one("SELECT * FROM images WHERE id=?", (image_id,))
        return dict(row) if row else None

    def set_image_status(self, image_id: int, status: str, error: str = "") -> None:
        self.db.execute("UPDATE images SET status=?, error=?, updated_at=? WHERE id=?",
                        (status, error, now(), image_id))

    def refresh_image_status(self, image_id: int) -> str:
        anns = self.annotations(image_id)
        live = [a for a in anns if a["status"] != "rejected"]
        if not live:
            status = "unannotated"
        elif all(a["status"] == "approved" for a in live):
            status = "reviewed"
        else:
            status = "annotated"
        current = self.image(image_id)
        # Keep 'failed' (unreadable image) unless the image now has annotations.
        if current and (current["status"] != "failed" or status != "unannotated"):
            self.set_image_status(image_id, status)
        return status

    # ========================================================= annotations
    def annotations(self, image_id: int | None = None, **filters) -> list[dict]:
        sql, params = "SELECT * FROM annotations WHERE 1=1", []
        if image_id:
            sql += " AND image_id=?"; params.append(image_id)
        for key in ("status", "source", "category", "brand_id"):
            if filters.get(key) is not None:
                sql += f" AND {key}=?"; params.append(filters[key])
        if filters.get("unknown_brand"):
            sql += " AND brand_id IS NULL AND category IN ('brand_name','brand_symbol')"
        if filters.get("max_confidence") is not None:
            sql += " AND confidence IS NOT NULL AND confidence < ?"; params.append(filters["max_confidence"])
        if filters.get("dataset_id"):
            sql += " AND image_id IN (SELECT id FROM images WHERE dataset_id=?)"; params.append(filters["dataset_id"])
        return [self._ann(r) for r in self.db.query(sql + " ORDER BY image_id, id", params)]

    def annotation(self, annotation_id: int) -> Optional[dict]:
        row = self.db.one("SELECT * FROM annotations WHERE id=?", (annotation_id,))
        return self._ann(row) if row else None

    def add_annotation(self, image_id: int, category: str, shape: str, coords, *,
                       brand_id: int | None = None, packaging: str = "", volume_ml: float | None = None,
                       text: str = "", confidence: float | None = None, source: str = "manual",
                       method: str = "", status: str | None = None) -> int:
        validate_coords(shape, coords)
        status = status or ("approved" if source == "manual" else "pending")
        locked = int(source == "manual" or status == "approved")
        stamp = now()
        ann_id = self.db.execute(
            "INSERT INTO annotations(image_id, category, shape, coords, brand_id, packaging, volume_ml,"
            " text, confidence, source, method, status, locked, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (image_id, category, shape, json.dumps(_round(coords)), brand_id, packaging, volume_ml,
             text, confidence, source, method, status, locked, stamp, stamp)).lastrowid
        self._log(ann_id, image_id, "created", f"{source}/{category}")
        self.refresh_image_status(image_id)
        return ann_id

    def update_annotation(self, annotation_id: int, **fields) -> dict:
        ann = self.annotation(annotation_id)
        if not ann:
            raise KeyError(annotation_id)
        allowed = {"category", "shape", "coords", "brand_id", "packaging", "volume_ml",
                   "text", "confidence", "status", "locked", "source", "method"}
        sets, params = [], []
        for key, value in fields.items():
            if key not in allowed:
                raise KeyError(key)
            if key == "coords":
                validate_coords(fields.get("shape", ann["shape"]), value)
                value = json.dumps(_round(value))
            sets.append(f"{key}=?"); params.append(value)
        if not sets:
            return ann
        # A human edit makes the annotation final: later AI runs must not replace it.
        if any(k in fields for k in ("coords", "category", "brand_id", "packaging", "volume_ml")):
            sets.append("locked=1")
        sets.append("updated_at=?"); params.append(now())
        self.db.execute(f"UPDATE annotations SET {', '.join(sets)} WHERE id=?", (*params, annotation_id))
        self._log(annotation_id, ann["image_id"], "updated", ", ".join(fields))
        self.refresh_image_status(ann["image_id"])
        return self.annotation(annotation_id)

    def set_status(self, annotation_ids: Iterable[int], status: str) -> int:
        if status not in STATUSES:
            raise ValueError(status)
        count = 0
        for ann_id in annotation_ids:
            ann = self.annotation(ann_id)
            if not ann:
                continue
            self.db.execute("UPDATE annotations SET status=?, locked=?, updated_at=? WHERE id=?",
                            (status, int(status == "approved" or ann["source"] == "manual"), now(), ann_id))
            self._log(ann_id, ann["image_id"], status)
            self.refresh_image_status(ann["image_id"])
            count += 1
        return count

    def delete_annotations(self, annotation_ids: Iterable[int]) -> int:
        count = 0
        for ann_id in annotation_ids:
            ann = self.annotation(ann_id)
            if not ann:
                continue
            self.db.execute("DELETE FROM annotations WHERE id=?", (ann_id,))
            self._log(ann_id, ann["image_id"], "deleted", json.dumps(ann, default=str))
            self.refresh_image_status(ann["image_id"])
            count += 1
        return count

    def replace_ai_annotations(self, image_id: int, new_annotations: list[dict]) -> int:
        """Swap unlocked AI annotations of an image for a new AI result.

        Locked annotations (manual, edited or approved) are kept untouched, so a
        new AI run never overwrites human work.
        """
        for ann in self.annotations(image_id):
            if ann["source"] == "ai" and not ann["locked"]:
                self.db.execute("DELETE FROM annotations WHERE id=?", (ann["id"],))
        for ann in new_annotations:
            self.add_annotation(image_id, ann["category"], ann["shape"], ann["coords"],
                                brand_id=ann.get("brand_id"), packaging=ann.get("packaging", ""),
                                volume_ml=ann.get("volume_ml"), text=ann.get("text", ""),
                                confidence=ann.get("confidence"), source="ai",
                                method=ann.get("method", ""), status="pending")
        self.refresh_image_status(image_id)
        return len(new_annotations)

    def history(self, image_id: int | None = None, limit: int = 500) -> list[dict]:
        sql, params = "SELECT * FROM history", []
        if image_id:
            sql += " WHERE image_id=?"; params.append(image_id)
        return [dict(r) for r in self.db.query(sql + " ORDER BY id DESC LIMIT ?", (*params, limit))]

    # =============================================================== runs
    def start_run(self, kind: str, dataset_id: int | None = None, mode: str = "",
                  models: str = "", settings: dict | None = None, total: int = 0, output: str = "") -> int:
        return self.db.execute(
            "INSERT INTO runs(kind, dataset_id, mode, models, settings, started_at, total, output)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (kind, dataset_id, mode, models, json.dumps(settings or {}), now(), total, output)).lastrowid

    def finish_run(self, run_id: int, status: str, succeeded: int = 0, failed: int = 0,
                   annotations: int = 0, error_report: str = "") -> None:
        self.db.execute(
            "UPDATE runs SET finished_at=?, status=?, succeeded=?, failed=?, annotations=?, error_report=?"
            " WHERE id=?", (now(), status, succeeded, failed, annotations, error_report, run_id))

    def runs(self, kind: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM runs", []
        if kind:
            sql += " WHERE kind=?"; params.append(kind)
        return [dict(r) for r in self.db.query(sql + " ORDER BY id DESC", params)]

    # ============================================================ statistics
    def stats(self, dataset_id: int | None = None) -> dict:
        images = self.images(dataset_id)
        anns = self.annotations(dataset_id=dataset_id) if dataset_id else self.annotations()
        live = [a for a in anns if a["status"] != "rejected"]
        conf = [a["confidence"] for a in anns if a["confidence"] is not None]
        status_counts = Counter(i["status"] for i in images)
        brand_names = {b["id"]: b["name"] for b in self.brands.all()}
        ai_runs = [r for r in self.runs("auto_annotation")
                   if (not dataset_id or r["dataset_id"] == dataset_id) and r["finished_at"]]
        speed = None
        if ai_runs:
            from datetime import datetime
            secs = sum((datetime.fromisoformat(r["finished_at"]) - datetime.fromisoformat(r["started_at"]))
                       .total_seconds() for r in ai_runs)
            done = sum(r["succeeded"] + r["failed"] for r in ai_runs)
            speed = done / secs if secs > 0 else None
        return {
            "total_images": len(images),
            "processed_images": sum(1 for i in images if i["status"] != "unannotated"),
            "remaining_images": status_counts.get("unannotated", 0),
            "failed_images": status_counts.get("failed", 0),
            "brand_name": sum(1 for a in live if a["category"] == "brand_name"),
            "brand_symbol": sum(1 for a in live if a["category"] == "brand_symbol"),
            "packaging": sum(1 for a in live if a["category"] == "packaging"),
            "unspecified": sum(1 for a in live if a["category"] == "unspecified"),
            "bbox": sum(1 for a in live if a["shape"] == "bbox"),
            "polygon": sum(1 for a in live if a["shape"] == "polygon"),
            "approved": sum(1 for a in anns if a["status"] == "approved"),
            "rejected": sum(1 for a in anns if a["status"] == "rejected"),
            "pending": sum(1 for a in anns if a["status"] == "pending"),
            "unknown_brands": sum(1 for a in live if a["brand_id"] is None
                                  and a["category"] in ("brand_name", "brand_symbol")),
            "average_confidence": (sum(conf) / len(conf)) if conf else None,
            "images_per_second": speed,
            "brand_distribution": Counter(brand_names.get(a["brand_id"], "Unknown") for a in live
                                          if a["category"] in ("brand_name", "brand_symbol", "unspecified")),
            "packaging_distribution": Counter(a["packaging"] or "unspecified" for a in live
                                              if a["category"] == "packaging"),
            "status_distribution": dict(status_counts),
        }

    # ============================================================ helpers
    def _log(self, ann_id, image_id, action, detail=""):
        self.db.execute("INSERT INTO history(annotation_id, image_id, action, detail, at) VALUES (?,?,?,?,?)",
                        (ann_id, image_id, action, detail, now()))

    @staticmethod
    def _ann(row) -> dict:
        d = dict(row)
        d["coords"] = json.loads(d["coords"])
        d["locked"] = bool(d["locked"])
        return d


# ---------------------------------------------------------------- helpers
def _round(coords):
    if coords and isinstance(coords[0], (list, tuple)):
        return [[round(float(x), 6), round(float(y), 6)] for x, y in coords]
    return [round(float(v), 6) for v in coords]


def validate_coords(shape: str, coords) -> None:
    """Normalised coordinates must lie in [0, 1] and describe a real area."""
    if shape == "bbox":
        if len(coords) != 4:
            raise ValueError("bbox needs [x1, y1, x2, y2]")
        x1, y1, x2, y2 = (float(v) for v in coords)
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(f"invalid bbox {coords}")
    elif shape == "polygon":
        if len(coords) < 3:
            raise ValueError("polygon needs at least 3 points")
        for x, y in coords:
            if not (0 <= float(x) <= 1 and 0 <= float(y) <= 1):
                raise ValueError(f"polygon point out of range: {(x, y)}")
    else:
        raise ValueError(f"unknown shape {shape}")


def _parse_yolo_line(parts: list[str]):
    """YOLO detection 'c xc yc w h' or segmentation 'c x1 y1 x2 y2 ...'."""
    try:
        values = [float(v) for v in parts[1:]]
    except (ValueError, IndexError):
        return None
    if len(values) == 4:
        xc, yc, w, h = values
        box = [max(0.0, xc - w / 2), max(0.0, yc - h / 2), min(1.0, xc + w / 2), min(1.0, yc + h / 2)]
        try:
            validate_coords("bbox", box)
        except ValueError:
            return None
        return "bbox", box
    if len(values) >= 6 and len(values) % 2 == 0:
        points = [[min(1.0, max(0.0, values[i])), min(1.0, max(0.0, values[i + 1]))]
                  for i in range(0, len(values), 2)]
        return "polygon", points
    return None


def bbox_of(shape: str, coords) -> list[float]:
    if shape == "bbox":
        return list(coords)
    xs, ys = [p[0] for p in coords], [p[1] for p in coords]
    return [min(xs), min(ys), max(xs), max(ys)]
