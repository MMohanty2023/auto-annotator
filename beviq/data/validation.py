"""Dataset validation: missing/empty labels, duplicates, class IDs, coordinates."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from beviq.core.image_io import IMAGE_EXTENSIONS


def validate_folder(root: str | Path, num_classes: int | None = None) -> dict:
    """Check YOLO label files beside images (read-only).

    Reports missing labels, empty labels (valid negatives, reported only),
    orphan labels, malformed lines, class IDs out of range, and box / polygon
    coordinates outside 0..1 or with no area.
    """
    root = Path(root)
    report = {key: [] for key in ("missing_labels", "empty_labels", "orphan_labels",
                                  "malformed_lines", "bad_class_ids", "bad_bbox", "bad_polygon")}
    images = {p.with_suffix(""): p for p in root.rglob("*")
              if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    labels = {p.with_suffix(""): p for p in root.rglob("*.txt") if p.name.lower() != "classes.txt"}
    for stem, image in images.items():
        if stem not in labels:
            report["missing_labels"].append(str(image))
    for stem, label in labels.items():
        if stem not in images:
            report["orphan_labels"].append(str(label))
            continue
        text = label.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            report["empty_labels"].append(str(label))
            continue
        for number, line in enumerate(text.splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            where = f"{label}:{number}"
            try:
                cls = int(parts[0])
                values = [float(v) for v in parts[1:]]
            except ValueError:
                report["malformed_lines"].append(where)
                continue
            if cls < 0 or (num_classes is not None and cls >= num_classes):
                report["bad_class_ids"].append(f"{where} (class {cls})")
            if len(values) == 4:
                xc, yc, w, h = values
                if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1
                        and xc - w / 2 >= -1e-6 and xc + w / 2 <= 1 + 1e-6
                        and yc - h / 2 >= -1e-6 and yc + h / 2 <= 1 + 1e-6):
                    report["bad_bbox"].append(where)
            elif len(values) >= 6 and len(values) % 2 == 0:
                if any(v < 0 or v > 1 for v in values):
                    report["bad_polygon"].append(where)
            else:
                report["malformed_lines"].append(where)
    report["summary"] = {key: len(value) for key, value in report.items() if isinstance(value, list)}
    report["summary"]["images"] = len(images)
    report["summary"]["labels"] = len(labels)
    return report


def find_duplicates(images: list[dict]) -> list[list[str]]:
    """Groups of images with identical content (same SHA-256)."""
    groups = defaultdict(list)
    for image in images:
        if image.get("sha256"):
            groups[image["sha256"]].append(image["path"])
    return [paths for paths in groups.values() if len(paths) > 1]
