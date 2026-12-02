"""Export annotations: YOLO detection, YOLO segmentation, JSON, CSV, dataset folder.

Class schemes
* category        -> classes: brand_name, brand_symbol, packaging (Brand ID in JSON/CSV)
* brand           -> one class per brand (frozen in class_map.json)
* brand_category  -> one class per (brand, category) pair
* packaging_type  -> one class per packaging type (packaging boxes only)
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from beviq.data.brands import format_brand_id
from beviq.data.store import CATEGORIES, PACKAGING_TYPES, AnnotationStore, bbox_of

FORMATS = {"yolo_detect": "YOLO Detection", "yolo_seg": "YOLO Segmentation",
           "json": "JSON", "csv": "CSV"}
SCHEMES = {"category": "Category classes (name / symbol / packaging)",
           "brand": "One class per brand", "brand_category": "Brand x category",
           "packaging_type": "Packaging type"}


def build_class_map(store: AnnotationStore, scheme: str, annotations: list[dict]) -> list[dict]:
    """Ordered list of {'name', 'brand_id', 'category', 'packaging'}; index = class id."""
    if scheme == "category":
        return [{"name": c, "category": c} for c in CATEGORIES]
    if scheme == "packaging_type":
        return [{"name": p, "packaging": p} for p in PACKAGING_TYPES]
    brands = {b["id"]: b for b in store.brands.all()}
    used = sorted({a["brand_id"] for a in annotations if a["brand_id"] in brands})
    if scheme == "brand":
        return [{"name": brands[b]["name"], "brand_id": b} for b in used]
    pairs = sorted({(a["brand_id"], a["category"]) for a in annotations
                    if a["brand_id"] in brands and a["category"] in CATEGORIES})
    return [{"name": f"{brands[b]['name']}__{c}", "brand_id": b, "category": c} for b, c in pairs]


def class_of(ann: dict, scheme: str, class_map: list[dict]):
    for index, entry in enumerate(class_map):
        if scheme == "category" and ann["category"] == entry["category"]:
            return index
        if scheme == "packaging_type" and ann["category"] == "packaging" and \
                (ann["packaging"] or "other") == entry["packaging"]:
            return index
        if scheme == "brand" and ann["brand_id"] == entry["brand_id"]:
            return index
        if scheme == "brand_category" and ann["brand_id"] == entry["brand_id"] \
                and ann["category"] == entry["category"]:
            return index
    return None


def collect(store: AnnotationStore, dataset_id: int | None, statuses: set[str],
            categories: set[str] | None = None) -> list[tuple[dict, list[dict]]]:
    pairs = []
    for image in store.images(dataset_id):
        anns = [a for a in store.annotations(image["id"]) if a["status"] in statuses
                and (categories is None or a["category"] in categories)]
        pairs.append((image, anns))
    return pairs


def yolo_line(ann: dict, cls: int, segmentation: bool) -> str:
    if segmentation:
        if ann["shape"] == "polygon":
            points = ann["coords"]
        else:
            x1, y1, x2, y2 = ann["coords"]
            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return f"{cls} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in points)
    x1, y1, x2, y2 = bbox_of(ann["shape"], ann["coords"])
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def export(store: AnnotationStore, out_dir: str | Path, fmt: str, *, dataset_id: int | None = None,
           scheme: str = "category", statuses: set[str] = frozenset({"approved"}),
           categories: set[str] | None = None, val_ratio: float = 0.2, copy_images: bool = True,
           include_empty: bool = True, seed: int = 42) -> dict:
    """Write an export into out_dir (never into the original dataset)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = collect(store, dataset_id, set(statuses), categories)
    all_anns = [a for _, anns in pairs for a in anns]
    brands = {b["id"]: b for b in store.brands.all()}
    report = {"format": fmt, "scheme": scheme, "images": 0, "annotations": 0, "skipped": Counter(),
              "output": str(out)}

    if fmt in ("json", "csv"):
        rows = []
        for image, anns in pairs:
            for a in anns:
                rows.append(_flat(image, a, brands))
        if fmt == "json":
            payload = {"images": [{"file": i["path"], "width": i["width"], "height": i["height"],
                                   "status": i["status"],
                                   "annotations": [_flat(i, a, brands) for a in anns]}
                                  for i, anns in pairs if anns or include_empty]}
            (out / "annotations.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            with open(out / "annotations.csv", "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(_flat({"path": "", "width": 1, "height": 1},
                                                                      _blank(), brands).keys()))
                writer.writeheader()
                writer.writerows(rows)
        report["images"] = sum(1 for _, a in pairs if a or include_empty)
        report["annotations"] = len(rows)
        return _finish(report)

    segmentation = fmt == "yolo_seg"
    class_map = build_class_map(store, scheme, all_anns)
    if not class_map:
        raise ValueError("No classes to export (no annotations match the chosen scheme/status).")
    usable = [(i, a) for i, a in pairs if (a or include_empty) and i["width"] > 0]
    rng = random.Random(seed)
    rng.shuffle(usable)
    n_val = int(round(len(usable) * val_ratio)) if len(usable) > 1 else 0
    used_names = set()
    for index, (image, anns) in enumerate(usable):
        split = "val" if index < n_val else "train"
        src = Path(image["path"])
        stem = src.stem
        if stem in used_names:                       # same file name in two brand folders
            stem = f"{image['folder']}_{stem}" if image["folder"] else f"{stem}_{image['id']}"
        used_names.add(stem)
        lines = []
        for a in anns:
            cls = class_of(a, scheme, class_map)
            if cls is None:
                report["skipped"][f"no class for category={a['category']} brand={a['brand_id']}"] += 1
                continue
            lines.append(yolo_line(a, cls, segmentation))
        if not lines and not include_empty:
            continue
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                             encoding="utf-8")
        if copy_images:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / "images" / split / f"{stem}{src.suffix.lower()}")
        report["images"] += 1
        report["annotations"] += len(lines)
    names = [c["name"] for c in class_map]
    (out / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (out / "class_map.json").write_text(json.dumps(
        [{"class_id": i, **c, "brand_code": format_brand_id(c.get("brand_id"))} for i, c in enumerate(class_map)],
        indent=2), encoding="utf-8")
    yaml_lines = [f"path: {out.resolve().as_posix()}", "train: images/train",
                  f"val: images/{'val' if n_val else 'train'}", f"nc: {len(names)}", "names:"]
    yaml_lines += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    report["classes"] = len(names)
    report["data_yaml"] = str(out / "data.yaml")
    return _finish(report)


def _finish(report: dict) -> dict:
    report["skipped"] = dict(report["skipped"])
    return report


def _blank() -> dict:
    return {"id": 0, "category": "", "shape": "bbox", "coords": [0, 0, 1, 1], "brand_id": None,
            "packaging": "", "volume_ml": None, "text": "", "confidence": None, "source": "",
            "status": "", "method": ""}


def _flat(image: dict, a: dict, brands: dict) -> dict:
    w, h = image.get("width") or 1, image.get("height") or 1
    x1, y1, x2, y2 = bbox_of(a["shape"], a["coords"])
    polygon = a["coords"] if a["shape"] == "polygon" else []
    brand = brands.get(a["brand_id"])
    return {
        "image": image.get("path", ""), "annotation_id": a["id"],
        "class_name": a["category"], "category": a["category"],
        "brand_id": format_brand_id(a["brand_id"]), "brand_name": brand["name"] if brand else "Unknown",
        "annotation_type": a["shape"],
        "bbox_x1": round(x1 * w, 1), "bbox_y1": round(y1 * h, 1),
        "bbox_x2": round(x2 * w, 1), "bbox_y2": round(y2 * h, 1),
        "bbox_normalized": json.dumps([round(v, 6) for v in (x1, y1, x2, y2)]),
        "polygon_normalized": json.dumps(polygon) if polygon else "",
        "packaging_type": a["packaging"], "volume_ml": a["volume_ml"] if a["volume_ml"] is not None else "",
        "ocr_text": a["text"], "confidence": "" if a["confidence"] is None else round(a["confidence"], 4),
        "source": a["source"], "method": a["method"], "approval_status": a["status"],
    }
