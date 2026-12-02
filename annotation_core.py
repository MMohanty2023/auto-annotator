import sys
import os
import cv2
import numpy as np
import glob
import shutil
import csv
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path


# PyQt5 UI Framework
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QDialog, QVBoxLayout, QHBoxLayout,
    QGridLayout, QScrollArea, QPushButton, QLabel, QComboBox, QStatusBar, QFrame,
    QMessageBox, QLineEdit, QFileDialog, QGroupBox, QRadioButton, QTextEdit,
    QTableWidget, QTableWidgetItem, QHeaderView, QTabWidget,
    QCompleter, QInputDialog, QCheckBox, QDialogButtonBox
)
from PyQt5.QtCore import Qt, QSize, pyqtSignal, QRect, QPoint, QThread
from PyQt5.QtGui import QPainter, QColor, QPixmap, QFont, QPen, QKeySequence, QImageReader

from beviq.core import dataset_ops, safety
from beviq.core.image_io import IMAGE_EXTENSIONS, read_image, write_image
from beviq.core import settings as beviq_settings


# Configured in beviq_settings.json ("default_dataset_path") or the BEVIQ_DATASET
# environment variable. None when unset or missing.
DEFAULT_DATASET_PATH = beviq_settings.default_dataset_path()
EXPERIMENTAL_ALIGNMENT_AUTO_SAVE_SCORE = 0.5
# Template matching without a geometric (feature) alignment is less reliable:
# on Bacardi_6 it scored 0.55-0.58 on the wrong place, so require more to auto-save.
FALLBACK_MATCH_AUTO_SAVE_SCORE = 0.70
YOLO = None


APP_STYLE = """
QMainWindow, QDialog, QWidget {
    background: #f8fafc;
    color: #1e293b;
    font-family: 'Segoe UI';
    font-size: 10pt;
}
QToolTip {
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #64748b;
    padding: 6px;
}
QPushButton {
    background: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 11px;
    min-height: 30px;
}
QPushButton:hover { background: #eef2ff; border-color: #6366f1; }
QPushButton:pressed { background: #c7d2fe; }
QPushButton:disabled { color: #94a3b8; background: #f1f5f9; border-color: #e2e8f0; }
QPushButton[role="primary"] { background: #4f46e5; color: white; border-color: #6366f1; font-weight: 600; }
QPushButton[role="success"] { background: #059669; color: white; border-color: #10b981; font-weight: 600; }
QPushButton[role="danger"] { background: #dc2626; color: white; border-color: #ef4444; }
QComboBox, QLineEdit, QTextEdit {
    background: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 5px 8px;
    selection-background-color: #2563eb;
}
QComboBox:hover, QLineEdit:focus, QTextEdit:focus { border-color: #6366f1; }
QComboBox QAbstractItemView { background: #ffffff; color: #1e293b; selection-background-color: #c7d2fe; }
QGroupBox { border: 1px solid #cbd5e1; border-radius: 8px; margin-top: 12px; padding: 12px 8px 8px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #4338ca; }
QScrollArea { background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 8px; }
QStatusBar { background: #eef2ff; color: #475569; border-top: 1px solid #cbd5e1; }
QLabel#sectionTitle { color: #1e293b; font-size: 12pt; font-weight: 600; }
QLabel#muted { color: #64748b; }
"""


def _normalize_accuracy_label(value):
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def calculate_prediction_csv_accuracy(csv_path):
    """Calculate model accuracy from a prediction CSV without touching images."""
    path = Path(csv_path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {"total": 0, "correct": 0, "incorrect": 0, "accuracy": 0.0,
                "detected": 0, "detected_accuracy": 0.0,
                "ground_truth_source": "Unavailable", "rows": []}

    def column_name(row, candidates):
        lowered = {str(key).strip().lower(): key for key in row}
        for candidate in candidates:
            if candidate.lower() in lowered:
                return lowered[candidate.lower()]
        return None

    sample = rows[0]
    actual_col = column_name(sample, ["Ground_Truth", "Actual_Brand", "True_Brand", "Brand_Name", "Brand"])
    pred_col = column_name(sample, ["Predicted_Bottle", "Predicted_Brand", "Predicted"])
    folder_col = column_name(sample, ["Folder", "Image_Folder", "Directory"])
    if pred_col is None:
        raise ValueError("Prediction CSV must contain Predicted_Bottle or Predicted_Brand.")

    source = actual_col or "Folder (provisional)"
    evaluated = []
    for row in rows:
        actual = str(row.get(actual_col, "") if actual_col else "").strip()
        if not actual and folder_col:
            actual = re.split(r"[\\/]", str(row.get(folder_col, "")).strip())[-1]
        predicted = str(row.get(pred_col, "")).strip()
        is_detected = bool(predicted) and _normalize_accuracy_label(predicted) not in {"no detection", "none", "nan"}
        evaluated.append({
            "image": row.get("Image", row.get("Image_Name", "")),
            "actual": actual or "GROUND TRUTH MISSING",
            "predicted": predicted or "NO DETECTION",
            "correct": bool(actual) and is_detected and _normalize_accuracy_label(actual) == _normalize_accuracy_label(predicted),
        })
    correct = sum(1 for row in evaluated if row["correct"])
    detected = sum(1 for row in evaluated if row["predicted"] != "NO DETECTION")
    detected_correct = sum(1 for row in evaluated if row["correct"] and row["predicted"] != "NO DETECTION")
    return {
        "total": len(evaluated),
        "correct": correct,
        "incorrect": len(evaluated) - correct,
        "accuracy": round(correct / len(evaluated) * 100, 2) if evaluated else 0.0,
        "detected": detected,
        "detected_accuracy": round(detected_correct / detected * 100, 2) if detected else 0.0,
        "ground_truth_source": source,
        "rows": evaluated,
    }




def _default_crop_model():
    """Configured cropping model, else the bundled pretrained model (models/yolo11n.pt)."""
    configured = beviq_settings.crop_model_path()
    if configured.is_file():
        return configured
    bundled = Path(__file__).resolve().parent / "models" / "yolo11n.pt"
    if bundled.is_file():
        return bundled
    return configured


def _get_yolo():
    global YOLO
    if YOLO is None:
        from ultralytics import YOLO as yolo_class
        YOLO = yolo_class
    return YOLO




def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))




def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()




def _label_sha256(path):
    """Hash a label file ignoring CRLF/LF differences (Windows text mode)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def unedited_auto_entries(brand_folder, report_directory):
    """{label path key: (manifest path, entry)} for auto labels never edited since."""
    folder = Path(brand_folder).resolve()
    latest = {}
    for manifest_path in sorted(Path(report_directory).glob("*.undo.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if Path(manifest.get("brand_folder", "")).resolve() != folder:
            continue
        for entry in manifest.get("generated", []):
            latest[_path_key(entry["label_path"])] = (manifest_path, entry)
    result = {}
    for key, (manifest_path, entry) in latest.items():
        try:
            if Path(entry["label_path"]).is_file() and \
                    _label_sha256(entry["label_path"]) == entry["sha256"]:
                result[key] = (manifest_path, entry)
        except OSError:
            pass
    return result


def labels_needing_review(brand_folder, report_directory):
    """Weak auto boxes that were saved by 'Annotate ALL' and not yet checked."""
    return {key for key, (_, entry) in unedited_auto_entries(brand_folder, report_directory).items()
            if entry.get("needs_review")}


def mark_labels_reviewed(label_paths, report_directory):
    """Clear the needs_review flag for these labels in their undo manifests."""
    wanted = {_path_key(path) for path in label_paths}
    changed = 0
    for manifest_path in Path(report_directory).glob("*.undo.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        dirty = False
        for entry in manifest.get("generated", []):
            if entry.get("needs_review") and _path_key(entry["label_path"]) in wanted:
                entry["needs_review"] = False
                dirty = True
                changed += 1
        if dirty:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return changed


def find_unedited_auto_labels(brand_folder, report_directory):
    """Label files created by earlier Annotate-for-All runs and never edited since.

    Uses the undo manifests (which store each generated label's hash), so a
    label the user changed by hand is never reported as replaceable.
    """
    folder = Path(brand_folder).resolve()
    latest = {}
    for manifest_path in sorted(Path(report_directory).glob("*.undo.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if Path(manifest.get("brand_folder", "")).resolve() != folder:
            continue
        for entry in manifest.get("generated", []):
            latest[_path_key(entry["label_path"])] = entry
    unedited = set()
    for key, entry in latest.items():
        label = Path(entry["label_path"])
        try:
            if label.is_file() and _label_sha256(label) == entry["sha256"]:
                unedited.add(key)
        except OSError:
            pass
    return unedited


def _legacy_transfer_annotations_by_visual_alignment(reference_image, target_image, annotations):
    """Experimental ORB/homography transfer for visually similar images."""
    reference = cv2.imread(str(reference_image))
    target = cv2.imread(str(target_image))
    if reference is None or target is None:
        return [], 0.0, "image could not be decoded"


    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=4000)
    reference_points, reference_descriptors = orb.detectAndCompute(
        reference_gray, None
    )
    target_points, target_descriptors = orb.detectAndCompute(target_gray, None)
    if (reference_descriptors is None or target_descriptors is None
            or len(reference_points) < 12 or len(target_points) < 12):
        return [], 0.0, "not enough visual features"


    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(reference_descriptors, target_descriptors, k=2)
    matches = [
        first for pair in pairs if len(pair) == 2
        for first, second in [pair] if first.distance < 0.75 * second.distance
    ]
    if len(matches) < 12:
        return [], 0.0, f"only {len(matches)} reliable feature matches"


    source_points = np.float32([
        reference_points[match.queryIdx].pt for match in matches
    ]).reshape(-1, 1, 2)
    destination_points = np.float32([
        target_points[match.trainIdx].pt for match in matches
    ]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(
        source_points, destination_points, cv2.RANSAC, 5.0
    )
    if homography is None or mask is None:
        return [], 0.0, "homography could not be estimated"


    inlier_count = int(mask.ravel().sum())
    inlier_ratio = inlier_count / max(1, len(matches))
    if inlier_count < 8 or inlier_ratio < 0.25:
        return [], 0.0, (
            f"weak alignment ({inlier_count} inliers, {inlier_ratio:.0%})"
        )


    target_height, target_width = target.shape[:2]
    transferred = []
    for annotation in annotations:
        corners = np.float32([
            [annotation["x1"], annotation["y1"]],
            [annotation["x2"], annotation["y1"]],
            [annotation["x2"], annotation["y2"]],
            [annotation["x1"], annotation["y2"]],
        ]).reshape(-1, 1, 2)
        warped = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
        if not np.isfinite(warped).all():
            continue
        inside = (
            (warped[:, 0] >= 0) & (warped[:, 0] <= target_width)
            & (warped[:, 1] >= 0) & (warped[:, 1] <= target_height)
        )
        if int(inside.sum()) < 3:
            continue


        x1 = max(0.0, float(warped[:, 0].min()))
        y1 = max(0.0, float(warped[:, 1].min()))
        x2 = min(float(target_width), float(warped[:, 0].max()))
        y2 = min(float(target_height), float(warped[:, 1].max()))
        box_width, box_height = x2 - x1, y2 - y1
        box_area_ratio = (box_width * box_height) / (
            float(target_width) * float(target_height)
        )
        if (box_width < 3 or box_height < 3
                or box_area_ratio < 0.0002 or box_area_ratio > 0.85):
            continue
        transferred.append({
            "class": "0",
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })


    if not transferred:
        return [], 0.0, "alignment found, but transformed box was not plausible"
    alignment_score = min(1.0, inlier_count / 30.0) * inlier_ratio
    return transferred, alignment_score, (
        f"experimental alignment: {inlier_count} inliers, "
        f"{inlier_ratio:.0%} inlier ratio"
    )




def _box_is_plausible(x1, y1, x2, y2, image_width, image_height):
    width = x2 - x1
    height = y2 - y1
    area_ratio = (width * height) / max(1.0, image_width * image_height)
    return width >= 3 and height >= 3 and 0.00005 <= area_ratio <= 0.85


def project_annotation_box(annotation, homography, image_width, image_height):
    """Project one reference box into a target image and validate its bounds."""
    corners = np.float32([
        [annotation["x1"], annotation["y1"]],
        [annotation["x2"], annotation["y1"]],
        [annotation["x2"], annotation["y2"]],
        [annotation["x1"], annotation["y2"]],
    ]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    if not np.isfinite(warped).all():
        return None
    inside = (
        (warped[:, 0] >= 0) & (warped[:, 0] <= image_width)
        & (warped[:, 1] >= 0) & (warped[:, 1] <= image_height)
    )
    if int(inside.sum()) < 3:
        return None
    x1 = max(0.0, float(warped[:, 0].min()))
    y1 = max(0.0, float(warped[:, 1].min()))
    x2 = min(float(image_width), float(warped[:, 0].max()))
    y2 = min(float(image_height), float(warped[:, 1].max()))
    if not _box_is_plausible(x1, y1, x2, y2, image_width, image_height):
        return None
    return {
        "class": annotation.get("class", "0"),
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
    }


def tighten_annotation_box(image, annotation):
    """Trim plain background around a transferred box while preserving its class."""
    height, width = image.shape[:2]
    x1 = max(0, min(width - 1, int(round(annotation["x1"]))))
    y1 = max(0, min(height - 1, int(round(annotation["y1"]))))
    x2 = max(x1 + 1, min(width, int(round(annotation["x2"]))))
    y2 = max(y1 + 1, min(height, int(round(annotation["y2"]))))
    roi = image[y1:y2, x1:x2]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return annotation.copy()

    border = max(1, min(5, roi.shape[0] // 8, roi.shape[1] // 8))
    border_pixels = np.concatenate([
        roi[:border].reshape(-1, 3),
        roi[-border:].reshape(-1, 3),
        roi[:, :border].reshape(-1, 3),
        roi[:, -border:].reshape(-1, 3),
    ])
    background = np.median(border_pixels, axis=0)
    difference = np.linalg.norm(roi.astype(np.float32) - background, axis=2)
    threshold = max(18.0, float(np.percentile(difference, 70)))
    mask = (difference > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    component_count, labels, component_stats, _ = cv2.connectedComponentsWithStats(mask)
    if component_count > 1:
        largest_index = 1 + int(np.argmax(component_stats[1:, cv2.CC_STAT_AREA]))
        largest_component = int(component_stats[largest_index, cv2.CC_STAT_AREA])
        foreground_pixels = int(np.count_nonzero(mask))
        if largest_component < max(12, int(foreground_pixels * 0.35)):
            return annotation.copy()
        residual = roi[labels != largest_index]
        if len(residual) and float(np.std(residual.astype(np.float32))) > 12.0:
            return annotation.copy()
    ys, xs = np.where(mask > 0)
    if len(xs) < max(8, int(roi.shape[0] * roi.shape[1] * 0.01)):
        return annotation.copy()
    local_x1, local_x2 = int(xs.min()), int(xs.max()) + 1
    local_y1, local_y2 = int(ys.min()), int(ys.max()) + 1
    foreground_area = (local_x2 - local_x1) * (local_y2 - local_y1)
    roi_area = roi.shape[0] * roi.shape[1]
    if foreground_area / max(1, roi_area) > 0.85:
        return annotation.copy()
    padding = 2
    return {
        "class": annotation.get("class", "0"),
        "x1": max(0.0, float(x1 + local_x1 - padding)),
        "y1": max(0.0, float(y1 + local_y1 - padding)),
        "x2": min(float(width), float(x1 + local_x2 + padding)),
        "y2": min(float(height), float(y1 + local_y2 + padding)),
    }


def _reference_region(reference_gray, annotation):
    height, width = reference_gray.shape[:2]
    x1, y1 = float(annotation["x1"]), float(annotation["y1"])
    x2, y2 = float(annotation["x2"]), float(annotation["y2"])
    box_width, box_height = x2 - x1, y2 - y1
    if box_width < 3 or box_height < 3:
        return None
    margin_x = max(4.0, box_width * 0.35)
    margin_y = max(4.0, box_height * 0.35)
    crop_x1 = max(0, int(np.floor(x1 - margin_x)))
    crop_y1 = max(0, int(np.floor(y1 - margin_y)))
    crop_x2 = min(width, int(np.ceil(x2 + margin_x)))
    crop_y2 = min(height, int(np.ceil(y2 + margin_y)))
    template = reference_gray[crop_y1:crop_y2, crop_x1:crop_x2]
    if template.size == 0:
        return None
    return template, (x1 - crop_x1, y1 - crop_y1, x2 - crop_x1, y2 - crop_y1)


def _match_reference_region(reference_gray, target_gray, annotation, scale_range=(0.20, 2.5)):
    """Multi-scale template match. Returns (box, score, scale) or (None, 0.0, None)."""
    prepared = _reference_region(reference_gray, annotation)
    if prepared is None:
        return None, 0.0, None
    template, relative_box = prepared
    target_height, target_width = target_gray.shape[:2]
    best_score, best_box, best_scale = -1.0, None, None
    low, high = scale_range
    if high <= low:
        return None, 0.0, None
    for scale in np.geomspace(low, high, 26):
        scaled_width = max(3, int(round(template.shape[1] * scale)))
        scaled_height = max(3, int(round(template.shape[0] * scale)))
        if scaled_width > target_width or scaled_height > target_height:
            continue
        scaled_template = cv2.resize(
            template, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA
        )
        result = cv2.matchTemplate(target_gray, scaled_template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score > best_score:
            best_score, best_scale = float(score), float(scale)
            x1, y1, x2, y2 = relative_box
            best_box = {
                "class": annotation.get("class", "0"),
                "x1": location[0] + x1 * scale,
                "y1": location[1] + y1 * scale,
                "x2": location[0] + x2 * scale,
                "y2": location[1] + y2 * scale,
            }
    if best_box is None or not _box_is_plausible(
            best_box["x1"], best_box["y1"], best_box["x2"], best_box["y2"],
            target_width, target_height):
        return None, 0.0, None
    for key, limit in (("x1", target_width), ("x2", target_width),
                       ("y1", target_height), ("y2", target_height)):
        best_box[key] = max(0.0, min(float(limit), best_box[key]))
    return best_box, max(0.0, best_score), best_scale


def _find_reference_homography(reference_gray, target_gray):
    orb = cv2.ORB_create(nfeatures=4000)
    reference_points, reference_descriptors = orb.detectAndCompute(
        reference_gray, None
    )
    target_points, target_descriptors = orb.detectAndCompute(target_gray, None)
    if (reference_descriptors is None or target_descriptors is None
            or len(reference_points) < 12 or len(target_points) < 12):
        return None, 0.0, "not enough visual features"
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(reference_descriptors, target_descriptors, k=2)
    matches = [
        first for pair in pairs if len(pair) == 2
        for first, second in [pair] if first.distance < 0.75 * second.distance
    ]
    if len(matches) < 12:
        return None, 0.0, f"only {len(matches)} reliable feature matches"
    source_points = np.float32([
        reference_points[match.queryIdx].pt for match in matches
    ]).reshape(-1, 1, 2)
    destination_points = np.float32([
        target_points[match.trainIdx].pt for match in matches
    ]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(
        source_points, destination_points, cv2.RANSAC, 5.0
    )
    if homography is None or mask is None:
        return None, 0.0, "homography could not be estimated"
    inlier_count = int(mask.ravel().sum())
    inlier_ratio = inlier_count / max(1, len(matches))
    if inlier_count < 8 or inlier_ratio < 0.25:
        return None, 0.0, (
            f"weak alignment ({inlier_count} inliers, {inlier_ratio:.0%} inlier ratio)"
        )
    score = min(1.0, inlier_count / 30.0) * inlier_ratio
    return homography, score, (
        f"ORB alignment: {inlier_count} inliers, {inlier_ratio:.0%} inlier ratio"
    )


SHAPE_SEARCH_MAX_SIDE = 800


def _shape_search(reference_gray, target_gray, region):
    """Find the reference region at ANY size and in either polarity.

    Uses only the pixels inside the reference box (no surrounding context), so a
    small logo on a bottle label can be found as a large logo on a poster, and a
    dark-on-light logo as light-on-dark. It localises well, but its score cannot
    reliably prove the logo is present (a round logo also matches round
    highlights), so its results are always previews for a human to accept.
    Returns (box, score, scale) in target coordinates, or (None, 0.0, None).
    """
    x1, y1 = int(round(region["x1"])), int(round(region["y1"]))
    x2, y2 = int(round(region["x2"])), int(round(region["y2"]))
    template = reference_gray[max(0, y1):y2, max(0, x1):x2]
    if template.shape[0] < 6 or template.shape[1] < 6 or float(template.std()) < 4.0:
        return None, 0.0, None
    shrink = min(1.0, SHAPE_SEARCH_MAX_SIDE / float(max(target_gray.shape[:2])))
    target = (cv2.resize(target_gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
              if shrink < 1.0 else target_gray)
    target_height, target_width = target.shape[:2]
    best_score, best = -1.0, None
    for candidate in (template, 255 - template):
        for scale in np.geomspace(0.4, 14.0, 40):
            width = int(round(candidate.shape[1] * scale))
            height = int(round(candidate.shape[0] * scale))
            if width < 8 or height < 8 or width > target_width or height > target_height:
                continue
            resized = cv2.resize(candidate, (width, height), interpolation=cv2.INTER_LINEAR)
            result = cv2.matchTemplate(target, resized, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(result)
            if score > best_score:
                best_score, best = float(score), (location, width, height, scale)
    if best is None:
        return None, 0.0, None
    (left, top), width, height, scale = best
    box = {
        "class": region.get("class", "0"),
        "x1": left / shrink, "y1": top / shrink,
        "x2": (left + width) / shrink, "y2": (top + height) / shrink,
    }
    return box, max(0.0, best_score), scale / shrink


def _box_iou(a, b):
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    area = lambda box: max(0.0, box["x2"] - box["x1"]) * max(0.0, box["y2"] - box["y1"])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _union_box(annotations):
    return {
        "class": annotations[0].get("class", "0"),
        "x1": min(float(a["x1"]) for a in annotations),
        "y1": min(float(a["y1"]) for a in annotations),
        "x2": max(float(a["x2"]) for a in annotations),
        "y2": max(float(a["y2"]) for a in annotations),
    }


def transfer_annotations_by_visual_alignment(reference_image, target_image, annotations):
    """Transfer every reference box (kept separate) to a target image.

    1. Feature alignment (ORB + RANSAC homography): one geometric transform
       moves all boxes together, so a name box and a symbol box keep their
       relative layout.
    2. Fallback: multi-scale template match of the region covering ALL boxes
       (a larger template gives far fewer false matches than a small logo),
       restricted to scales consistent with the two image sizes. Each box
       keeps its position inside that region.
    A partial result is never returned: either every box transfers or none.
    """
    reference = read_image(reference_image)
    target = read_image(target_image)
    if reference is None or target is None:
        return [], 0.0, "image could not be decoded"
    if not annotations:
        return [], 0.0, "reference has no annotations"
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    target_height, target_width = target.shape[:2]
    reference_height, reference_width = reference.shape[:2]

    homography, score, reason = _find_reference_homography(reference_gray, target_gray)
    if homography is not None:
        projected = [
            project_annotation_box(annotation, homography, target_width, target_height)
            for annotation in annotations
        ]
        if all(projected):
            return [tighten_annotation_box(target, box) for box in projected], score, reason
        reason = f"{reason}, but a projected box fell outside the image"

    # Expected size change between the two images; allow a generous band
    # around it so a logo on a small bottle shot can still be found.
    expected = float(np.sqrt((target_width * target_height)
                             / max(1.0, reference_width * reference_height)))
    scale_range = (max(0.15, expected * 0.4), min(4.0, expected * 2.5))
    region = _union_box(annotations)
    match, match_score, scale = _match_reference_region(
        reference_gray, target_gray, region, scale_range)
    # A context match is trusted only when the independent any-size search
    # agrees on the location (on Barefoot bottles, context matches scoring
    # 0.71-0.73 sat next to the logo). Otherwise the any-size search result is
    # offered as a preview.
    method = "fallback multi-scale match"
    shape, shape_score, shape_scale = _shape_search(reference_gray, target_gray, region)
    confirmed = (match is not None and shape is not None
                 and match_score >= FALLBACK_MATCH_AUTO_SAVE_SCORE
                 and _box_iou(match, shape) >= 0.5)
    if confirmed:
        method = "fallback multi-scale match confirmed by shape search"
    elif shape is not None:
        match, match_score, scale = shape, shape_score, shape_scale
        method = "shape search (any size/colour)"
    if match is None:
        return [], 0.0, f"no plausible match ({reason})"
    boxes = []
    for annotation in annotations:
        box = {
            "class": annotation.get("class", "0"),
            "x1": match["x1"] + (float(annotation["x1"]) - region["x1"]) * scale,
            "y1": match["y1"] + (float(annotation["y1"]) - region["y1"]) * scale,
            "x2": match["x1"] + (float(annotation["x2"]) - region["x1"]) * scale,
            "y2": match["y1"] + (float(annotation["y2"]) - region["y1"]) * scale,
        }
        for key, limit in (("x1", target_width), ("x2", target_width),
                           ("y1", target_height), ("y2", target_height)):
            box[key] = max(0.0, min(float(limit), box[key]))
        if not _box_is_plausible(box["x1"], box["y1"], box["x2"], box["y2"],
                                 target_width, target_height):
            return [], 0.0, f"matched region gives an implausible box ({reason})"
        boxes.append(box)
    return boxes, match_score, f"{method} after {reason}; score {match_score:.0%}"


def read_class_names(source):
    """Return a stable class-name-to-ID mapping from a file or iterable."""
    if isinstance(source, (str, Path)):
        values = Path(source).read_text(encoding="utf-8").splitlines()
    else:
        values = list(source)
    names = [str(value).strip() for value in values if str(value).strip()]
    return {name: index for index, name in enumerate(names)}


def filter_detections(detections, class_names, mode):
    """Filter model detections by semantic name/symbol mode."""
    filtered = []
    for detection in detections:
        class_name = str(class_names.get(detection["class_id"], "")).lower()
        is_name = any(term in class_name for term in ("name", "text"))
        is_symbol = any(term in class_name for term in ("symbol", "logo"))
        is_background = any(term in class_name for term in ("background", "other"))
        if mode == "name" and is_name:
            filtered.append(detection)
        elif mode == "symbol" and is_symbol:
            filtered.append(detection)
        elif mode in {"name_symbol", "all"} and not is_background:
            filtered.append(detection)
    return filtered


def detection_to_yolo_line(detection, image_width, image_height, output_class_id):
    """Serialize one xyxy detection as a normalized YOLO label line."""
    x1, y1, x2, y2 = (float(value) for value in detection["box"])
    x1 = max(0.0, min(x1, float(image_width)))
    y1 = max(0.0, min(y1, float(image_height)))
    x2 = max(0.0, min(x2, float(image_width)))
    y2 = max(0.0, min(y2, float(image_height)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("detection box must have positive width and height")
    xc = ((x1 + x2) / 2.0) / image_width
    yc = ((y1 + y2) / 2.0) / image_height
    width = (x2 - x1) / image_width
    height = (y2 - y1) / image_height
    return f"{output_class_id} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}"


def annotations_to_yolo_label_text(annotations, image_width, image_height,
                                   output_class_id="0"):
    """Serialize all valid image-space boxes as normalized YOLO labels."""
    lines = []
    for annotation in annotations:
        x1 = max(0.0, min(float(image_width), float(annotation["x1"])))
        y1 = max(0.0, min(float(image_height), float(annotation["y1"])))
        x2 = max(0.0, min(float(image_width), float(annotation["x2"])))
        y2 = max(0.0, min(float(image_height), float(annotation["y2"])))
        if x2 <= x1 or y2 <= y1:
            continue
        xc = ((x1 + x2) / 2.0) / image_width
        yc = ((y1 + y2) / 2.0) / image_height
        bw = (x2 - x1) / image_width
        bh = (y2 - y1) / image_height
        lines.append(f"{output_class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def annotations_for_mode(annotations, mode, image_size=None):
    """Validate the reference boxes for the chosen mode.

    * Name + Symbol: one or more boxes, each kept SEPARATE (never merged).
    * Name Only / Symbol Only: exactly one box.
    ``image_size`` = (width, height) of the reference image, used for the
    plausibility check.
    """
    def plausible(item):
        x1, y1 = float(item.get("x1", 0)), float(item.get("y1", 0))
        x2, y2 = float(item.get("x2", 0)), float(item.get("y2", 0))
        if image_size:
            width, height = image_size
        else:
            width = max(x2, 1.0) / 0.9
            height = max(y2, 1.0) / 0.9
        return _box_is_plausible(x1, y1, x2, y2, float(width), float(height))

    valid = [item.copy() for item in annotations if plausible(item)]
    if mode == "Name + Symbol":
        return valid
    return valid if len(valid) == 1 else []


class AnnotationBatchWorker(QThread):
    progress = pyqtSignal(int, int, str)
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)


    def __init__(self, brand_folder, reference_path, image_paths, weights_path,
                 confidence_threshold, mode, report_path, parent=None,
                 reference_annotations=None, use_reference_transfer=False,
                 replaceable_labels=None, save_weak=False):
        super().__init__(parent)
        self.brand_folder = str(brand_folder)
        self.reference_path = str(reference_path)
        self.image_paths = [str(path) for path in image_paths]
        self.weights_path = str(weights_path)
        self.confidence_threshold = confidence_threshold
        self.mode = mode
        self.report_path = str(report_path)
        self.reference_annotations = [
            annotation.copy() for annotation in (reference_annotations or [])
        ]
        self.use_reference_transfer = use_reference_transfer
        # Path keys of earlier auto-generated, unedited labels the user agreed to replace.
        self.replaceable_labels = set(replaceable_labels or ())
        # "Annotate ALL": also save weak matches, flagged as needing review.
        self.save_weak = save_weak
        self._session = None


    def run(self):
        started = time.perf_counter()
        generated = []
        try:
            model = None
            if not self.use_reference_transfer:
                model = _get_yolo()(self.weights_path)
                names = model.names
                if not isinstance(names, dict):
                    names = dict(enumerate(names))
                class_zero_name = next(
                    (name for class_id, name in names.items()
                     if str(class_id) == "0"),
                    None,
                )
                if len(names) != 1 or str(class_zero_name) != "Brand_Label":
                    detected_classes = ", ".join(
                        f"{class_id}: {name}" for class_id, name in names.items()
                    ) or "none"
                    raise ValueError(
                        f"The selected model has classes [{detected_classes}], but "
                        "Annotate for All requires exactly one class: "
                        "0: Brand_Label. The reference box does not train the model. "
                        "Use train_brand_model.py with varied, corrected examples "
                        "for this mode, then select its best.pt weights."
                    )


            rows = [{
                "image_filename": Path(self.reference_path).name,
                "brand_folder": Path(self.brand_folder).name,
                "annotation_status": "reference",
                "confidence": "",
                "reason_for_skipping": "manually annotated reference image",
            }]
            previews = {}
            counts = {
                "success": 0, "skipped_existing": 0, "low_confidence": 0, "needs_review": 0,
                "missing": 0, "failed": 0,
            }


            for index, image_path in enumerate(self.image_paths, 1):
                path = Path(image_path)
                label_path = path.with_suffix(".txt")
                row = {
                    "image_filename": path.name,
                    "brand_folder": Path(self.brand_folder).name,
                    "annotation_status": "",
                    "confidence": "",
                    "reason_for_skipping": "",
                }
                replacing = (label_path.exists()
                             and _path_key(label_path) in self.replaceable_labels)
                if label_path.exists() and not replacing:
                    counts["skipped_existing"] += 1
                    row["annotation_status"] = "skipped_existing"
                    row["reason_for_skipping"] = "label file already exists"
                    rows.append(row)
                    self.progress.emit(index, len(self.image_paths), path.name)
                    continue


                try:
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError("image could not be decoded")
                    candidates = []
                    if self.use_reference_transfer:
                        boxes, alignment_score, inference_reason = (
                            transfer_annotations_by_visual_alignment(
                                self.reference_path, path,
                                self.reference_annotations,
                            )
                        )
                        for annotation in boxes:
                            annotation["alignment_score"] = alignment_score
                            candidates.append((alignment_score, annotation))
                    else:
                        result = model.predict(
                            source=image, conf=0.001, verbose=False
                        )[0]
                        boxes = result.boxes
                        inference_reason = ""
                        if boxes is not None:
                            for box in boxes:
                                if int(box.cls[0].item()) != 0:
                                    continue
                                confidence = float(box.conf[0].item())
                                x1, y1, x2, y2 = [
                                    float(value) for value in box.xyxy[0].tolist()
                                ]
                                height, width = image.shape[:2]
                                x1 = max(0.0, min(x1, float(width)))
                                y1 = max(0.0, min(y1, float(height)))
                                x2 = max(0.0, min(x2, float(width)))
                                y2 = max(0.0, min(y2, float(height)))
                                if x2 > x1 and y2 > y1:
                                    candidates.append((confidence, {
                                        "class": "0", "x1": x1, "y1": y1,
                                        "x2": x2, "y2": y2,
                                        "confidence": confidence,
                                    }))


                    if not candidates:
                        counts["missing"] += 1
                        row["annotation_status"] = "missing"
                        row["reason_for_skipping"] = (
                            inference_reason or "no valid class-0 box found"
                        )
                    else:
                        confidence, annotation = max(candidates, key=lambda item: item[0])
                        selected_annotations = (
                            [item[1] for item in candidates]
                            if self.use_reference_transfer else [annotation]
                        )
                        if self.use_reference_transfer:
                            confidence = min(item[0] for item in candidates)
                        row["confidence"] = f"{confidence:.6f}"
                        threshold = self.confidence_threshold
                        if self.use_reference_transfer and inference_reason.startswith("fallback"):
                            threshold = max(threshold, FALLBACK_MATCH_AUTO_SAVE_SCORE)
                        if self.use_reference_transfer and inference_reason.startswith("shape search"):
                            threshold = float("inf")  # location only; a human must accept it
                        weak = confidence < threshold
                        if weak and not self.save_weak:
                            counts["low_confidence"] += 1
                            previews[_path_key(path)] = selected_annotations
                            row["annotation_status"] = "low_confidence"
                            if replacing:
                                row["reason_for_skipping"] = (
                                    f"{inference_reason}; weak match, earlier auto label kept")
                            elif self.use_reference_transfer:
                                row["reason_for_skipping"] = (
                                    f"{inference_reason}; preview only - review and accept"
                                )
                            else:
                                row["reason_for_skipping"] = (
                                    "below auto-save confidence threshold; preview only"
                                )
                        else:
                            height, width = image.shape[:2]
                            label_text = annotations_to_yolo_label_text(
                                selected_annotations, width, height
                            )
                            if not label_text:
                                raise ValueError("no valid annotation boxes")
                            created_file = False
                            backup = None
                            try:
                                if replacing:
                                    session = self._replace_session()
                                    session.write_text(label_path, label_text)
                                    backup = session.backup_path_for(label_path)
                                else:
                                    with open(label_path, "x", encoding="utf-8",
                                              newline="") as handle:
                                        created_file = True
                                        handle.write(label_text)
                            except FileExistsError:
                                counts["skipped_existing"] += 1
                                row["annotation_status"] = "skipped_existing"
                                row["reason_for_skipping"] = (
                                    "label file appeared during inference; preserved"
                                )
                            except Exception:
                                if created_file:
                                    try:
                                        label_path.unlink()
                                    except OSError:
                                        pass
                                raise
                            else:
                                if weak:
                                    counts["needs_review"] += 1
                                    row["annotation_status"] = "saved_needs_review"
                                else:
                                    counts["success"] += 1
                                    row["annotation_status"] = "success"
                                if self.use_reference_transfer:
                                    row["reason_for_skipping"] = (
                                        f"{inference_reason}; experimental box "
                                        "saved, manual review recommended"
                                    )
                                generated.append({
                                    "label_path": str(label_path.resolve()),
                                    "sha256": hashlib.sha256(
                                        label_text.encode("utf-8")
                                    ).hexdigest(),
                                    "backup": backup,
                                    "needs_review": bool(weak),
                                    "confidence": round(float(confidence), 4),
                                })
                except Exception as error:
                    counts["failed"] += 1
                    row["annotation_status"] = "failed"
                    row["reason_for_skipping"] = str(error)


                rows.append(row)
                self.progress.emit(index, len(self.image_paths), path.name)


            with open(self.report_path, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "image_filename", "brand_folder", "annotation_status",
                    "confidence", "reason_for_skipping",
                ])
                writer.writeheader()
                writer.writerows(rows)


            manifest_path = str(Path(self.report_path).with_suffix(".undo.json"))
            manifest = {
                "brand_folder": str(Path(self.brand_folder).resolve()),
                "generated": generated,
            }
            with open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2)


            self.completed.emit({
                "counts": counts,
                "total_images": len(self.image_paths) + 1,
                "processing_seconds": time.perf_counter() - started,
                "previews": previews,
                "report_path": self.report_path,
                "manifest_path": manifest_path,
                "mode": self.mode,
                "brand_folder": self.brand_folder,
                "method": (
                    "experimental_reference_transfer"
                    if self.use_reference_transfer else "yolo"
                ),
            })
        except Exception as error:
            for entry in generated:
                try:
                    label_path = Path(entry["label_path"])
                    if label_path.is_file() and _label_sha256(label_path) == entry["sha256"]:
                        if entry.get("backup"):
                            shutil.copy2(entry["backup"], label_path)
                        else:
                            label_path.unlink()
                except OSError:
                    pass
            self.failed.emit(str(error))

    def _replace_session(self):
        if self._session is None:
            self._session = safety.SafetySession("annotate for all replace")
        return self._session




# ==============================================================================
# SAFE DATASET TOOLS (shared by both pipeline dialogs)
# ==============================================================================
class SafeDatasetToolsMixin:
    """Dry-run-first dataset tools.

    Every tool first shows a read-only plan (and writes a CSV listing every file
    it would touch). Nothing changes unless the user explicitly applies it, and
    every applied change is backed up with an undo manifest. Images are never
    deleted: the cleanup tool moves files into a quarantine folder instead.

    Requires ``self.src_entry``, ``self.dest_entry``, ``self.class_entry``,
    ``self.radio_move``, ``self.brand_text_area`` and ``self.log(message)``.
    """

    def _source_root(self):
        src = self.src_entry.text().strip()
        if not src or not os.path.isdir(src):
            QMessageBox.critical(self, "Error", "Please pick a valid Input / Source Folder first!")
            return None
        return Path(src)

    def _log_paths(self, title, paths, limit=8):
        paths = list(paths)
        self.log(f"  {title}: {len(paths)}")
        for path in paths[:limit]:
            self.log(f"     · {path}")
        if len(paths) > limit:
            self.log(f"     … and {len(paths) - limit} more (see the plan report)")

    def _confirm_apply(self, title, text, apply_label="Apply (with backup)",
                       keep_label="Dry run only"):
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(title)
        box.setText(text)
        box.setInformativeText(
            f"Choose '{keep_label}' to leave every file unchanged. Applied changes "
            "are backed up and can be undone with 'Restore from Backup'."
        )
        apply_button = box.addButton(apply_label, QMessageBox.AcceptRole)
        keep_button = box.addButton(keep_label, QMessageBox.RejectRole)
        box.setDefaultButton(keep_button)
        box.exec_()
        return box.clickedButton() is apply_button

    def _choose_cleanup_categories(self, plan):
        dialog = QDialog(self)
        dialog.setWindowTitle("Clean Dataset - choose what to quarantine")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(
            "Nothing is deleted. Checked files are MOVED to a quarantine folder\n"
            "and can be restored at any time. Leave everything unchecked for a dry run."
        ))
        boxes = {}
        for key, label in dataset_ops.CLEANUP_CATEGORIES.items():
            count = len(plan["categories"][key])
            box = QCheckBox(f"{label}  ({count})")
            box.setEnabled(count > 0)
            boxes[key] = box
            layout.addWidget(box)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Quarantine checked files")
        buttons.button(QDialogButtonBox.Cancel).setText("Dry run only")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec_() != QDialog.Accepted:
            return []
        return [key for key, box in boxes.items() if box.isChecked()]

    def _log_session_done(self, session):
        self.log(f"   Backup / undo manifest: {session.manifest_path}")

    # ------------------------------------------------------------------ tools
    def run_cleanup(self):
        root = self._source_root()
        if root is None:
            return
        self.log("▶ Clean Dataset - dry run (nothing is changed yet)")
        plan = dataset_ops.plan_cleanup(root)
        rows = [{"category": key, "path": path}
                for key, paths in plan["categories"].items() for path in paths]
        report = dataset_ops.write_plan_report("cleanup", rows)
        for key, label in dataset_ops.CLEANUP_CATEGORIES.items():
            self._log_paths(label, plan["categories"][key])
        self.log(f"  Full list: {report}")
        if not rows:
            QMessageBox.information(self, "Clean Dataset", "No problems found.")
            return
        selected = self._choose_cleanup_categories(plan)
        if not selected:
            self.log("  Dry run only - nothing was changed.")
            return
        session = safety.SafetySession("clean dataset")
        counts = dataset_ops.apply_cleanup(plan, selected, session)
        total = sum(counts.values())
        self.log(f"✅ Moved {total} file(s) to quarantine: {session.quarantine_root}")
        self._log_session_done(session)
        QMessageBox.information(
            self, "Clean Dataset",
            f"Moved {total} file(s) to quarantine (nothing was deleted).\n\n"
            f"Quarantine folder:\n{session.quarantine_root}"
        )

    def run_rename(self):
        root = self._source_root()
        if root is None:
            return
        self.log("▶ Smart Renaming - dry run (nothing is changed yet)")
        plan = dataset_ops.plan_rename(root)
        report = dataset_ops.write_plan_report("rename", plan["renames"])
        for problem in plan["problems"]:
            self.log(f"  ⚠️ {problem}")
        self._log_paths("Files to rename", [f"{Path(op['path']).name} → {Path(op['dest']).name}"
                                            for op in plan["renames"]])
        self.log(f"  Full list: {report}")
        if not plan["renames"]:
            QMessageBox.information(self, "Smart Renaming", "Nothing needs renaming.")
            return
        folders = len({op["folder"] for op in plan["renames"]})
        if not self._confirm_apply(
                "Smart Renaming",
                f"Rename {len(plan['renames'])} file(s) in {folders} folder(s)?\n"
                "Each file keeps its real extension and its label follows it."):
            self.log("  Dry run only - nothing was changed.")
            return
        session = safety.SafetySession("smart rename")
        try:
            dataset_ops.apply_rename(plan, session)
        except Exception as error:
            self.log(f"❌ Renaming failed and was rolled back: {error}")
            QMessageBox.critical(self, "Smart Renaming",
                                 f"Renaming failed and was rolled back:\n{error}")
            return
        self.log(f"✅ Renamed {len(plan['renames'])} file(s).")
        self._log_session_done(session)
        QMessageBox.information(self, "Smart Renaming", "File renaming completed successfully!")

    def run_class_sync(self):
        root = self._source_root()
        if root is None:
            return
        reference = self.class_entry.text().strip()
        if not reference or not os.path.isfile(reference):
            QMessageBox.critical(self, "Error", "Please select the reference classes.txt file!")
            return
        self.log("▶ Sync Class IDs - dry run (nothing is changed yet)")
        plan = dataset_ops.plan_class_sync(root, reference)
        report = dataset_ops.write_plan_report(
            "class_sync", [{"path": c["path"], "new_id": c["new_id"]} for c in plan["changes"]])
        self._log_paths("Label files to rewrite", [c["path"] for c in plan["changes"]])
        self._log_paths("classes.txt files to update", plan["classes_updates"])
        self._log_paths("Folders not in classes.txt (skipped)", plan["unmatched"])
        if plan["multi_class_files"]:
            self._log_paths("⚠️ Label files with SEVERAL class IDs", plan["multi_class_files"])
        self.log(f"  Full list: {report}")
        if not (plan["changes"] or plan["classes_updates"] or plan["unmatched"]):
            QMessageBox.information(self, "Sync Class IDs", "All class IDs are already in sync.")
            return
        text = (f"Rewrite class IDs in {len(plan['changes'])} label file(s) and update "
                f"{len(plan['classes_updates'])} classes.txt file(s)?")
        if plan["multi_class_files"]:
            text += (f"\n\n⚠️ {len(plan['multi_class_files'])} label file(s) contain more than "
                     "one class ID. Syncing gives every box the brand-folder ID and erases "
                     "those other classes.")
        if not self._confirm_apply("Sync Class IDs", text):
            self.log("  Dry run only - nothing was changed.")
            return
        session = safety.SafetySession("sync class ids")
        counts = dataset_ops.apply_class_sync(plan, session)
        self.log(f"✅ Updated {counts['labels']} label file(s) and "
                 f"{counts['classes_files']} classes.txt file(s).")
        self._log_session_done(session)
        QMessageBox.information(self, "Sync Class IDs", "Label sync complete (backed up).")

    def run_folder_transfer(self):
        root = self._source_root()
        if root is None:
            return
        dest = self.dest_entry.text().strip()
        if not dest:
            QMessageBox.critical(self, "Error", "Folder transfer needs an Output / Destination folder!")
            return
        brands = [line.strip() for line in self.brand_text_area.toPlainText().splitlines() if line.strip()]
        if not brands:
            QMessageBox.critical(self, "Error", "Please paste at least one brand name in the text box!")
            return
        mode = "move" if self.radio_move.isChecked() else "copy"
        self.log(f"▶ Folder transfer ({mode.upper()}) - dry run (nothing is changed yet)")
        plan = dataset_ops.plan_folder_transfer(root, dest, brands)
        self._log_paths(f"Folders to {mode}", [op["brand"] for op in plan["ops"]])
        self._log_paths("Not found in source", plan["missing"])
        self._log_paths("Already in destination (skipped, never overwritten)", plan["conflicts"])
        if not plan["ops"]:
            QMessageBox.information(self, "Folder Transfer", "No folders to transfer.")
            return
        warning = ("MOVE: the folders will be removed from the source location."
                   if mode == "move" else "COPY: the source folders stay where they are.")
        if not self._confirm_apply("Folder Transfer",
                                   f"{mode.title()} {len(plan['ops'])} folder(s) to\n{dest}?\n\n{warning}"):
            self.log("  Dry run only - nothing was changed.")
            return
        session = safety.SafetySession(f"folder {mode}")
        result = dataset_ops.apply_folder_transfer(plan, mode, session)
        for error in result["errors"]:
            self.log(f"❌ {error}")
        self.log(f"✅ Transfer completed: {result['done']} folder(s).")
        self._log_session_done(session)
        QMessageBox.information(
            self, "Folder Transfer",
            f"Processed: {result['done']}\nSkipped: {len(plan['missing']) + len(plan['conflicts'])}"
            f"\nErrors: {len(result['errors'])}"
        )

    # ------------------------------------------------------------- cropping
    def _browse_crop_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO model for cropping", "",
                                              "YOLO model (*.pt)")
        if path:
            self.crop_model_entry.setText(os.path.normpath(path))
            settings = beviq_settings.load_settings()
            settings["crop_model_path"] = os.path.normpath(path)
            beviq_settings.save_settings(settings)

    def _crop_model_path(self):
        """Return a usable cropping model path, asking the user to pick one if needed."""
        entry = getattr(self, "crop_model_entry", None)
        raw = entry.text().strip() if entry is not None else str(_default_crop_model())
        if raw and os.path.isfile(raw):
            return raw
        QMessageBox.information(
            self, "Select Cropping Model",
            f"The cropping model was not found:\n{raw or '(none set)'}\n\n"
            "Select a YOLO .pt model. It crops whatever that model detects "
            "(for example best.pt crops brand labels).")
        start = str(Path(raw).parent) if raw and Path(raw).parent.is_dir() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO model for cropping", start,
                                              "YOLO model (*.pt)")
        if not path:
            self.log("⚠️ Cropping cancelled: no YOLO model selected.")
            return None
        settings = beviq_settings.load_settings()
        settings["crop_model_path"] = os.path.normpath(path)
        beviq_settings.save_settings(settings)
        if entry is not None:
            entry.setText(os.path.normpath(path))
        return path

    def run_yolo_cropping(self):
        root = self._source_root()
        if root is None:
            return
        dest = self.dest_entry.text().strip()
        if not dest:
            QMessageBox.critical(self, "Error", "Cropping needs an Output / Destination folder!")
            return
        model_path = self._crop_model_path()
        if not model_path:
            return
        try:
            user_limit = int(self.crop_limit_entry.text().strip() or 0)
        except ValueError:
            user_limit = 0
        output_root = Path(dest)
        output_key = os.path.normcase(str(output_root.resolve()))
        brands = [d for d in dataset_ops.brand_dirs(root)
                  if os.path.normcase(str(d.resolve())) != output_key]
        if len(brands) != len(dataset_ops.brand_dirs(root)):
            self.log(f"⚠️ Output folder is inside the input folder; '{output_root.name}' "
                     "is skipped (it is not a brand).")

        self.log(f"▶ Loading YOLO model: {model_path}")
        QApplication.processEvents()
        try:
            model = _get_yolo()(model_path)
        except Exception as error:
            self.log(f"❌ Could not load the model: {error}")
            QMessageBox.critical(self, "Cropping", f"Could not load the model:\n{error}")
            return
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        # A general-purpose (COCO) model also detects people, cars, etc.
        # Keep only beverage containers so the crops are products.
        lowered = {cid: str(name).lower() for cid, name in names.items()}
        keep_ids = None
        if "person" in lowered.values() and "bottle" in lowered.values():
            keep_ids = {cid for cid, name in lowered.items()
                        if name in {"bottle", "wine glass", "cup"}}
            self.log("   General model detected: cropping only bottle / cup / wine glass.")
        self.log(f"   Model classes: {len(names)} "
                 f"({', '.join(str(n) for n in list(names.values())[:5])}{' …' if len(names) > 5 else ''})")
        total_crops = skipped_existing = unreadable = 0
        for brand_dir in brands:
            image_paths = sorted(p for p in brand_dir.iterdir()
                                 if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if not image_paths:
                continue
            if user_limit > 0:
                image_paths = image_paths[:user_limit]
            dest_brand_dir = output_root / brand_dir.name
            dest_brand_dir.mkdir(parents=True, exist_ok=True)
            brand_crops = 0
            for img_path in image_paths:
                QApplication.processEvents()
                img = read_image(img_path)
                if img is None:
                    unreadable += 1
                    continue
                result = model.predict(source=img, conf=0.35, verbose=False)[0]
                if result.boxes is None:
                    continue
                for i, box in enumerate(result.boxes):
                    if keep_ids is not None and int(box.cls[0].item()) not in keep_ids:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
                    cropped = img[y1:y2, x1:x2]
                    if cropped.size == 0:
                        continue
                    class_name = re.sub(r'[<>:"/\\|?*]+', "_", str(names.get(int(box.cls[0].item()), "obj")))
                    target = dest_brand_dir / f"{img_path.stem}crop{class_name}_{i}.png"
                    if target.exists():
                        skipped_existing += 1   # crops are generated output: refresh them
                    write_image(target, cropped)
                    brand_crops += 1
            total_crops += brand_crops
            self.log(f"📂 {brand_dir.name}: {len(image_paths)} image(s) → {brand_crops} crop(s)")
        self.log(f"✅ Cropping finished: {total_crops} crop(s) saved to {output_root} "
                 f"({skipped_existing} replaced earlier crops, {unreadable} unreadable). "
                 "Original images were not changed.")
        QMessageBox.information(self, "Cropping", f"Saved {total_crops} crop(s) to:\n{output_root}")

    # ------------------------------------------------- auto annotation
    def browse_model(self, target_entry):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model", "", "YOLO Models (*.pt);;All Files (*)"
        )
        if path:
            target_entry.setText(os.path.normpath(path))

    def run_auto_annotation(self):
        """Run a selected custom YOLO model over every brand folder."""
        src = Path(self.src_entry.text().strip())
        model_path = Path(self.auto_model_entry.text().strip())
        if not src.is_dir():
            QMessageBox.critical(self, "Error", "Please select a valid Input / Source Folder first!")
            return
        if not model_path.is_file():
            QMessageBox.critical(self, "Error", "Please select a valid trained YOLO .pt model first!")
            return

        mode_labels = {
            "Name + Symbol": "name_symbol",
            "Name only": "name",
            "Symbol only": "symbol",
        }
        mode_label = self.auto_mode_combo.currentText()
        mode = mode_labels[mode_label]
        try:
            confidence = float(self.auto_confidence_entry.text().strip())
            if not 0.05 <= confidence <= 0.99:
                raise ValueError
        except ValueError:
            QMessageBox.critical(self, "Error", "Confidence must be a number between 0.05 and 0.99.")
            return

        # The output folder may live inside the input folder (e.g. a crops folder).
        # It is not a brand: skip it and keep it out of the class-ID numbering.
        dest_raw = self.dest_entry.text().strip()
        excluded = os.path.normcase(str(Path(dest_raw).resolve())) if dest_raw else None

        def is_brand(folder):
            return (folder.is_dir() and not folder.name.startswith((".", "_"))
                    and os.path.normcase(str(folder.resolve())) != excluded)

        root_classes_path = src / "classes.txt"
        if root_classes_path.exists():
            class_map = read_class_names(root_classes_path)
        else:
            class_map = read_class_names(sorted(
                folder.name for folder in src.iterdir() if is_brand(folder)
            ))
            self.log("⚠️ Root classes.txt not found; using sorted brand-folder order for class IDs.")

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
        brand_dirs = sorted(folder for folder in src.iterdir() if is_brand(folder))
        if excluded and any(os.path.normcase(str(f.resolve())) == excluded for f in src.iterdir()):
            self.log(f"⚠️ Output folder '{Path(dest_raw).name}' is inside the input folder; skipped.")
        if not brand_dirs:
            QMessageBox.warning(self, "No Brand Folders", "The input folder has no brand subfolders.")
            return

        self.log(f"▶ Starting auto-annotation: {mode_label}, confidence={confidence:.2f}")
        self.log(f"Loading custom YOLO model: {model_path}")
        report_rows = []
        counters = {"annotated": 0, "existing": 0, "no_detection": 0, "unreadable": 0, "missing_class": 0, "failed": 0}
        try:
            model = _get_yolo()(str(model_path))
            raw_names = model.names
            if isinstance(raw_names, dict):
                class_names = {int(key): str(value) for key, value in raw_names.items()}
            else:
                class_names = {idx: str(value) for idx, value in enumerate(raw_names)}

            semantic_names = " ".join(class_names.values()).lower()
            if mode in {"name", "symbol"} and not any(term in semantic_names for term in ("name", "text", "symbol", "logo")):
                self.log("⚠️ Selected model has no obvious name/symbol class names; use Name + Symbol or a semantic model.")

            total_images = sum(
                1 for brand_dir in brand_dirs
                for path in brand_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in image_extensions
            )
            processed = 0
            overwrite = self.auto_overwrite_checkbox.isChecked()
            session = safety.SafetySession(f"yolo auto annotation {mode}")

            for brand_dir in brand_dirs:
                brand_name = brand_dir.name
                if brand_name not in class_map:
                    counters["missing_class"] += 1
                    self.log(f"⚠️ Skipping '{brand_name}': not found in classes.txt.")
                    continue
                output_class_id = class_map[brand_name]
                image_paths = sorted(
                    path for path in brand_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in image_extensions
                )
                for image_path in image_paths:
                    processed += 1
                    row = {"brand": brand_name, "image": str(image_path), "status": "", "detections": 0, "mode": mode_label}
                    txt_path = image_path.with_suffix(".txt")
                    if txt_path.exists() and not overwrite:
                        counters["existing"] += 1
                        row["status"] = "existing_label_preserved"
                        report_rows.append(row)
                        continue
                    try:
                        image = read_image(image_path)
                        if image is None:
                            counters["unreadable"] += 1
                            row["status"] = "unreadable"
                            report_rows.append(row)
                            continue
                        height, width = image.shape[:2]
                        result = model.predict(source=image, conf=confidence, verbose=False)[0]
                        detections = []
                        if result.boxes is not None:
                            for box in result.boxes:
                                detections.append({
                                    "class_id": int(box.cls[0].item()),
                                    "box": tuple(float(value) for value in box.xyxy[0].tolist()),
                                    "confidence": float(box.conf[0].item()),
                                })
                        detections = filter_detections(detections, class_names, mode)
                        if not detections:
                            counters["no_detection"] += 1
                            row["status"] = "no_detection"
                            report_rows.append(row)
                            continue
                        lines = [detection_to_yolo_line(detection, width, height, output_class_id) for detection in detections]
                        # Existing labels (overwrite mode) are backed up first.
                        session.write_text(txt_path, "\n".join(lines) + "\n")
                        counters["annotated"] += 1
                        row["status"] = "annotated"
                        row["detections"] = len(lines)
                        report_rows.append(row)
                    except Exception as exc:
                        counters["failed"] += 1
                        row["status"] = f"failed: {exc}"
                        report_rows.append(row)
                    if processed % 25 == 0 or processed == total_images:
                        self.log(f"Auto-annotation progress: {processed}/{total_images}")

            session.finish()
            report_dir = beviq_settings.workspace_dir() / "reports"
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_dir / f"{session.session_id}_auto_annotation_report.csv"
            self.log(f"↩ Undo manifest: {session.manifest_path}")
            with report_path.open("w", newline="", encoding="utf-8") as report_file:
                writer = csv.DictWriter(report_file, fieldnames=["brand", "image", "status", "detections", "mode"])
                writer.writeheader()
                writer.writerows(report_rows)
            summary = " | ".join(f"{key}: {value}" for key, value in counters.items())
            self.log(f"✅ Auto-annotation finished: {summary}")
            self.log(f"📄 Report saved to: {report_path}")
            QMessageBox.information(self, "Auto-Annotation Complete", f"Batch auto-annotation completed.\n\n{summary}\n\nReport:\n{report_path}")
        except Exception as exc:
            self.log(f"❌ Auto-annotation failed: {exc}")
            QMessageBox.critical(self, "Auto-Annotation Error", str(exc))

    def restore_from_backup(self):
        start = beviq_settings.workspace_dir() / "manifests"
        path, _ = QFileDialog.getOpenFileName(
            self, "Select the operation to undo", str(start if start.is_dir() else Path.home()),
            "Backup manifest (*.json)")
        if not path:
            return
        try:
            preview = safety.restore_session(path, dry_run=True)
        except (OSError, ValueError, KeyError) as error:
            QMessageBox.critical(self, "Restore from Backup", f"Cannot read manifest:\n{error}")
            return
        count, skipped = len(preview["restored"]), preview["skipped"]
        for item in skipped:
            self.log(f"  skip: {item['path']} - {item['reason']}")
        if count == 0:
            QMessageBox.information(self, "Restore from Backup",
                                    f"Nothing to restore. {len(skipped)} item(s) skipped (see log).")
            return
        if not self._confirm_apply(
                "Restore from Backup",
                f"Return {count} file(s)/folder(s) to their state before this operation?\n"
                f"{len(skipped)} item(s) will be skipped (see log).",
                apply_label="Restore", keep_label="Cancel"):
            return
        result = safety.restore_session(path)
        self.log(f"✅ Restored {len(result['restored'])} item(s); skipped {len(result['skipped'])}.")
        if result["restore_manifest"]:
            self.log(f"   This restore can itself be undone: {result['restore_manifest']}")
        QMessageBox.information(self, "Restore from Backup",
                                f"Restored {len(result['restored'])} item(s).")


# ==============================================================================
# PART 1: PIPELINE AUTOMATION CONTROL PANEL (Originally Gui_3.py)
# ==============================================================================
class PipelineControlDialog(SafeDatasetToolsMixin, QDialog):
    """
    Houses the automated pipeline operations converted to native PyQt5 layout
    to avoid running broken cross-framework event loops.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Account360 AI Dataset Pipeline Control 🚀")
        self.resize(750, 750)
        self.detected_model = str(beviq_settings.crop_model_path())
        self.setup_ui()
        if DEFAULT_DATASET_PATH is not None:
            self.src_entry.setText(str(DEFAULT_DATASET_PATH))


    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)


        # --- PATH CONFIGURATION ---
        path_group = QGroupBox(" Global Path Configuration Defaults ")
        path_layout = QGridLayout(path_group)
        
        path_layout.addWidget(QLabel("Input / Source Folder:"), 0, 0)
        self.src_entry = QLineEdit()
        path_layout.addWidget(self.src_entry, 0, 1)
        btn_src = QPushButton("Browse")
        btn_src.clicked.connect(lambda: self.browse_path(self.src_entry, is_dir=True))
        path_layout.addWidget(btn_src, 0, 2)


        path_layout.addWidget(QLabel("Output / Destination Folder:"), 1, 0)
        self.dest_entry = QLineEdit()
        path_layout.addWidget(self.dest_entry, 1, 1)
        btn_dest = QPushButton("Browse")
        btn_dest.clicked.connect(lambda: self.browse_path(self.dest_entry, is_dir=True))
        path_layout.addWidget(btn_dest, 1, 2)


        path_layout.addWidget(QLabel("Reference classes.txt File:"), 2, 0)
        self.class_entry = QLineEdit()
        path_layout.addWidget(self.class_entry, 2, 1)
        btn_class = QPushButton("Browse")
        btn_class.clicked.connect(lambda: self.browse_path(self.class_entry, is_dir=False))
        path_layout.addWidget(btn_class, 2, 2)

        path_layout.addWidget(QLabel("Cropping Model (.pt):"), 3, 0)
        self.crop_model_entry = QLineEdit(str(_default_crop_model()))
        path_layout.addWidget(self.crop_model_entry, 3, 1)
        btn_model = QPushButton("Browse")
        btn_model.clicked.connect(self._browse_crop_model)
        path_layout.addWidget(btn_model, 3, 2)
        
        layout.addWidget(path_group)


        # --- MIDDLE SETTINGS ---
        mid_layout = QHBoxLayout()
        
        crop_group = QGroupBox(" Cropping Limit Settings ")
        crop_vbox = QVBoxLayout(crop_group)
        crop_vbox.addWidget(QLabel("Max Images to Crop per Brand:\n(Leave 0 or blank for ALL)"))
        self.crop_limit_entry = QLineEdit("0")
        crop_vbox.addWidget(self.crop_limit_entry)
        mid_layout.addWidget(crop_group)


        transfer_group = QGroupBox(" Folder Transfer Configuration ")
        trans_vbox = QVBoxLayout(transfer_group)
        self.radio_move = QRadioButton("Move Folders (Cut-Paste)")
        self.radio_copy = QRadioButton("Copy Folders (Duplicate)")
        self.radio_copy.setChecked(True)
        trans_vbox.addWidget(self.radio_copy)
        trans_vbox.addWidget(self.radio_move)
        mid_layout.addWidget(transfer_group)
        
        layout.addLayout(mid_layout)

        auto_group = QGroupBox(" Auto-Annotation Settings ")
        auto_layout = QGridLayout(auto_group)
        auto_layout.addWidget(QLabel("Auto-Annotation YOLO Model (.pt):"), 0, 0)
        self.auto_model_entry = QLineEdit()
        self.auto_model_entry.setPlaceholderText("Select a trained name/symbol YOLO model")
        auto_layout.addWidget(self.auto_model_entry, 0, 1, 1, 2)
        btn_auto_model = QPushButton("Browse")
        btn_auto_model.clicked.connect(lambda: self.browse_model(self.auto_model_entry))
        auto_layout.addWidget(btn_auto_model, 0, 3)
        auto_layout.addWidget(QLabel("Annotation mode:"), 1, 0)
        self.auto_mode_combo = QComboBox()
        self.auto_mode_combo.addItems(["Name + Symbol", "Name only", "Symbol only"])
        auto_layout.addWidget(self.auto_mode_combo, 1, 1)
        auto_layout.addWidget(QLabel("Confidence (0.05-0.99):"), 1, 2)
        self.auto_confidence_entry = QLineEdit("0.35")
        auto_layout.addWidget(self.auto_confidence_entry, 1, 3)
        self.auto_overwrite_checkbox = QCheckBox("Overwrite existing .txt labels (backed up first)")
        auto_layout.addWidget(self.auto_overwrite_checkbox, 2, 0, 1, 2)
        auto_layout.addWidget(QLabel("Name/symbol modes require model classes containing "
                                     "name/text or symbol/logo."), 2, 2, 1, 2)
        layout.addWidget(auto_group)


        # --- BRAND PASTE AREA ---
        brand_group = QGroupBox(" Step 5: Copy / Paste Filtered Brand Names Here (One name per line) ")
        brand_vbox = QVBoxLayout(brand_group)
        self.brand_text_area = QTextEdit()
        self.brand_text_area.setMaximumHeight(100)
        brand_vbox.addWidget(self.brand_text_area)
        layout.addWidget(brand_group)


        # --- EXECUTION UTILITIES ---
        action_group = QGroupBox(" Pipeline Execution Tools ")
        action_grid = QGridLayout(action_group)
        
        btn_clean = QPushButton("1. Clean Dataset (preview → quarantine)")
        btn_clean.clicked.connect(self.run_cleanup)
        action_grid.addWidget(btn_clean, 0, 0)


        btn_rename = QPushButton("2. Smart Renaming (preview first)")
        btn_rename.clicked.connect(self.run_rename)
        action_grid.addWidget(btn_rename, 0, 1)


        btn_sync = QPushButton("3. Sync Class IDs (preview first)")
        btn_sync.clicked.connect(self.run_class_sync)
        action_grid.addWidget(btn_sync, 1, 0)


        btn_crop = QPushButton("4. YOLO Brand Cropping")
        btn_crop.clicked.connect(self.run_yolo_cropping)
        action_grid.addWidget(btn_crop, 1, 1)


        self.btn_transfer = QPushButton("5. Execute Filtered Folder Transfer (Move/Copy)")
        self.btn_transfer.clicked.connect(self.run_folder_transfer)
        action_grid.addWidget(self.btn_transfer, 2, 0, 1, 2)

        btn_restore = QPushButton("↩ Restore from Backup (undo an operation)")
        btn_restore.clicked.connect(self.restore_from_backup)
        btn_auto = QPushButton("6. Auto Annotate All Brand Folders")
        btn_auto.setProperty("role", "primary")
        btn_auto.clicked.connect(self.run_auto_annotation)
        action_grid.addWidget(btn_auto, 3, 0, 1, 2)
        action_grid.addWidget(btn_restore, 4, 0, 1, 2)

        layout.addWidget(action_group)


        # --- LOG SCREEN ---
        layout.addWidget(QLabel(" Real-Time Process Logs "))
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("background-color: #1e1e1e; color: #a9b7c6; font-family: Consolas; font-size: 11px;")
        layout.addWidget(self.log_text)


    def browse_path(self, target_entry, is_dir=True):
        if is_dir:
            path = QFileDialog.getExistingDirectory(self, "Select Directory")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select File", "", "Text Files (*.txt);;All Files (*)")
        if path:
            target_entry.setText(os.path.normpath(path))


    def log(self, message):
        self.log_text.append(message)
        QApplication.processEvents()






# ==============================================================================
# PART 2: CORE ANNOTATION INTERACTION CLASSES (Originally main_3.py)
# ==============================================================================
class AnnotationWidget(QWidget):
    annotationChanged = pyqtSignal(str, list)
    
    def __init__(self, image_path, target_size=400, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.target_size = target_size
        self.annotations = []
        self.selected = False
        
        self.qpixmap = None
        self.cached_pixmap = None
        self.last_size = QSize()
        
        self.load_image()
        self.load_annotations()
        self.is_dirty = False
        
        self.setFixedSize(self.target_size, self.target_size)
        self.setStyleSheet("border: 1px solid #334155; border-radius: 8px;")
        self.setCursor(Qt.PointingHandCursor)
        
    def load_image(self):
        try:
            reader = QImageReader(self.image_path)
            reader.setAutoTransform(True)
            orig_size = reader.size()
            self.image_width = orig_size.width()
            self.image_height = orig_size.height()
            
            if self.image_width <= 0 or self.image_height <= 0:
                return


            max_dim = max(200, int(self.target_size * 1.5))
            if self.image_width > max_dim or self.image_height > max_dim:
                ratio = min(max_dim / self.image_width, max_dim / self.image_height)
                load_size = QSize(int(self.image_width * ratio), int(self.image_height * ratio))
                reader.setScaledSize(load_size)
            
            qimage = reader.read()
            if qimage.isNull():
                return
            
            self.qpixmap = QPixmap.fromImage(qimage)
            self.cached_pixmap = None
        except Exception as e:
            print(f"Error loading image {self.image_path}: {e}")
    
    def load_annotations(self):
        txt_path = os.path.splitext(self.image_path)[0] + '.txt'
        self.annotations = []
        
        if os.path.exists(txt_path):
            try:
                with open(txt_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls = parts[0]
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            x1 = (x_center - width/2) * self.image_width
                            y1 = (y_center - height/2) * self.image_height
                            x2 = (x_center + width/2) * self.image_width
                            y2 = (y_center + height/2) * self.image_height
                            
                            self.annotations.append({
                                'class': cls,
                                'x1': x1, 'y1': y1,
                                'x2': x2, 'y2': y2
                            })
                self.is_dirty = False
            except Exception as e:
                print(f"Error loading annotations for {self.image_path}: {e}")
        else:
            self.is_dirty = False
    
    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            if hasattr(self, 'image_path') and self.parent():
                main_window = self.window()
                if hasattr(main_window, 'annotation_widgets') and main_window.annotation_widgets:
                    widgets_list = main_window.annotation_widgets
                    curr_idx = widgets_list.index(self)
                    dialog = ImagePreviewDialog(widgets_list, curr_idx, main_window)
                    dialog.exec_()
        super().mouseDoubleClickEvent(event)


    def save_annotations(self):
        if not self.is_dirty:
            return False
        txt_path = os.path.splitext(self.image_path)[0] + '.txt'
        # Every overwrite or removal is backed up first and recorded in the
        # "manual edits" manifest, so it can be undone with Restore from Backup.
        try:
            if not self.annotations:
                changed = safety.safe_remove_label(txt_path)
            else:
                lines = []
                for ann in self.annotations:
                    x_center = ((ann['x1'] + ann['x2']) / 2) / self.image_width
                    y_center = ((ann['y1'] + ann['y2']) / 2) / self.image_height
                    width = (ann['x2'] - ann['x1']) / self.image_width
                    height = (ann['y2'] - ann['y1']) / self.image_height
                    lines.append(f"{ann['class']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                changed = safety.safe_write_label(txt_path, "".join(lines))
        except OSError as e:
            print(f"Error saving {txt_path}: {e}")
            return False
        self.is_dirty = False
        self.is_preview = False
        if changed:
            self.needs_review = False
        owner = self.window()
        if hasattr(owner, "review_previews"):
            owner.review_previews.pop(_path_key(self.image_path), None)
        return changed
    
    def paintEvent(self, event):
        painter = QPainter(self)
        if self.selected:
            painter.fillRect(self.rect(), QColor(224, 231, 255))
        else:
            painter.fillRect(self.rect(), QColor(255, 255, 255))
        
        if self.qpixmap and not self.qpixmap.isNull():
            if self.cached_pixmap is None or self.size() != self.last_size:
                self.last_size = self.size()
                self.cached_pixmap = self.qpixmap.scaled(
                    self.width() - 4, self.height() - 4,
                    Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            x = (self.width() - self.cached_pixmap.width()) // 2
            y = (self.height() - self.cached_pixmap.height()) // 2
            painter.drawPixmap(x, y, self.cached_pixmap)
            self.draw_annotations(painter, x, y, self.cached_pixmap.width(), self.cached_pixmap.height())
        
        filename = os.path.basename(self.image_path)
        painter.setPen(QColor(30, 41, 59))
        painter.setFont(QFont('Segoe UI', 8, QFont.Bold))
        painter.drawText(5, 15, filename[:20] + ("..." if len(filename) > 20 else ""))
        
        if self.selected:
            painter.setPen(QPen(QColor(79, 70, 229), 3))
        else:
            painter.setPen(QPen(QColor(203, 213, 225), 1))
        painter.drawRect(0, 0, self.width() - 1, self.height() - 1)
    
    def draw_annotations(self, painter, offset_x, offset_y, scaled_width, scaled_height):
        for ann in self.annotations:
            scale_x = scaled_width / self.image_width
            scale_y = scaled_height / self.image_height
            x1 = ann['x1'] * scale_x + offset_x
            y1 = ann['y1'] * scale_y + offset_y
            x2 = ann['x2'] * scale_x + offset_x
            y2 = ann['y2'] * scale_y + offset_y
            if getattr(self, "needs_review", False):
                # Weak match saved by "Annotate ALL": please check.
                painter.setPen(QPen(QColor(234, 179, 8), 3))
            elif getattr(self, "is_preview", False):
                # Unsaved weak match from Annotate for All: review before saving.
                painter.setPen(QPen(QColor(249, 115, 22), 2, Qt.DashLine))
            else:
                painter.setPen(QPen(QColor(0, 255, 0), 2))
            painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selected = not self.selected
            self.update()
            self.annotationChanged.emit(self.image_path, self.annotations)
        super().mousePressEvent(event)


    def clear_annotations(self):
        self.annotations = []
        self.is_dirty = True
        self.update()




class ImagePreviewDialog(QDialog):
    MAX_WIDTH = 1200
    MAX_HEIGHT = 800


    def __init__(self, widgets_list, current_index, parent=None):
        super().__init__(parent)
        self.widgets_list = widgets_list
        self.current_index = current_index
        self.setFixedSize(self.MAX_WIDTH + 20, self.MAX_HEIGHT + 130)


        self.mode = "MOVE"
        self.selected_idx = -1
        self.drawing = False
        self.start_pos = None
        self.current_rect = None
        self.handle_size = 12
        self.active_handle = None
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(5)
        
        button_layout = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Prev Image (A)")
        self.btn_prev.clicked.connect(self.prev_image)
        button_layout.addWidget(self.btn_prev)
        
        self.btn_next = QPushButton("Next Image ▶ (D)")
        self.btn_next.clicked.connect(self.next_image)
        button_layout.addWidget(self.btn_next)
        
        button_layout.addSpacing(15)
        self.btn_add = QPushButton("➕ Add Annotation (X)")
        self.btn_add.clicked.connect(self.set_add_mode)
        button_layout.addWidget(self.btn_add)
        
        self.btn_crop = QPushButton("✂️ Crop Image (C)")
        self.btn_crop.clicked.connect(self.set_crop_mode)
        button_layout.addWidget(self.btn_crop)
        
        button_layout.addStretch()
        self.btn_save = QPushButton("💾 Save & Exit (S)")
        self.btn_save.clicked.connect(self.save_and_close)
        self.btn_save.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 5px;")
        button_layout.addWidget(self.btn_save)
        
        self.btn_cancel = QPushButton("❌ Cancel (Esc)")
        self.btn_cancel.clicked.connect(self.reject)
        button_layout.addWidget(self.btn_cancel)
        layout.addLayout(button_layout)
        # Buttons must not steal keyboard focus, or A/D/X/C/S/Delete stop working.
        for button in (self.btn_prev, self.btn_next, self.btn_add,
                       self.btn_crop, self.btn_save, self.btn_cancel):
            button.setFocusPolicy(Qt.NoFocus)


        self.info_label = QLabel("Click a box to select/move | A/D to Navigate | S to Save")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("color: blue; font-weight: bold;")
        layout.addWidget(self.info_label)


        self.image_label = QLabel(self)
        self.image_label.setFixedSize(self.MAX_WIDTH, self.MAX_HEIGHT)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMouseTracking(True)
        self.image_label.setStyleSheet("background-color: #eee; border: 1px solid #ccc;")
        layout.addWidget(self.image_label, 0, Qt.AlignCenter)
        
        self.scaled_width = 0
        self.scaled_height = 0
        self.offset_x = 0
        self.offset_y = 0

        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()
        self.load_image_context(self.current_index)


    def load_image_context(self, index):
        self.current_index = index
        self.parent_widget = self.widgets_list[self.current_index]
        self.image_path = self.parent_widget.image_path
        
        self.setWindowTitle(f"Edit [{self.current_index + 1}/{len(self.widgets_list)}] - {os.path.basename(self.image_path)}")
        
        reader = QImageReader(self.image_path)
        reader.setAutoTransform(True)
        self.image_width = self.parent_widget.image_width
        self.image_height = self.parent_widget.image_height
        
        if self.image_width > self.MAX_WIDTH or self.image_height > self.MAX_HEIGHT:
            ratio = min(self.MAX_WIDTH / self.image_width, self.MAX_HEIGHT / self.image_height)
            reader.setScaledSize(QSize(int(self.image_width * ratio), int(self.image_height * ratio)))
        
        hr_image = reader.read()
        self.original_pixmap = QPixmap.fromImage(hr_image) if not hr_image.isNull() else self.parent_widget.qpixmap
        self.annotations = [ann.copy() for ann in self.parent_widget.annotations]
        # Weak Annotate-for-All matches arrive as unsaved previews.
        self.is_preview = bool(getattr(self.parent_widget, "is_preview", False))
        self.needs_review = bool(getattr(self.parent_widget, "needs_review", False))
        self.loaded_annotations = [ann.copy() for ann in self.annotations]
        
        self.selected_idx = -1
        self.drawing = False
        self.current_rect = None
        self.active_handle = None
        self.mode = "MOVE"
        self.info_label.setText(f"Loaded: {os.path.basename(self.image_path)} | Mode: MOVE")
        if self.is_preview:
            self.info_label.setText(
                f"{os.path.basename(self.image_path)}: dashed orange = UNSAVED weak-match "
                "suggestion. Drag/resize it onto the brand, or Delete it and draw (X); "
                "press S to save. A/D/Esc leave it unsaved.")
        
        self.btn_prev.setEnabled(self.current_index > 0)
        self.btn_next.setEnabled(self.current_index < len(self.widgets_list) - 1)
        self.update_display()


    def save_current_context_changes(self, explicit=False):
        if self.parent_widget:
            # Never save an untouched weak-match preview just by navigating away.
            if self.is_preview and not explicit and self.annotations == self.loaded_annotations:
                return
            self.parent_widget.annotations = self.annotations
            self.parent_widget.is_dirty = True
            self.parent_widget.save_annotations()
            self.parent_widget.update()


    def next_image(self):
        if self.current_index < len(self.widgets_list) - 1:
            self.save_current_context_changes()
            self.load_image_context(self.current_index + 1)


    def prev_image(self):
        if self.current_index > 0:
            self.save_current_context_changes()
            self.load_image_context(self.current_index - 1)


    def set_add_mode(self):
        self.mode = "ADD"
        self.selected_idx = -1
        self.info_label.setText("MODE: ADD - Drag mouse to create a new box")
        self.update_display()


    def set_crop_mode(self):
        self.mode = "CROP"
        self.selected_idx = -1
        self.info_label.setText("MODE: CROP - Draw/Select area, then press SAVE to crop")
        self.update_display()


    def update_display(self):
        if self.original_pixmap.isNull(): return
        scaled = self.original_pixmap.scaled(self.MAX_WIDTH, self.MAX_HEIGHT, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        
        self.scaled_width = scaled.width()
        self.scaled_height = scaled.height()
        self.offset_x = (self.MAX_WIDTH - self.scaled_width) // 2
        self.offset_y = (self.MAX_HEIGHT - self.scaled_height) // 2


        canvas = QPixmap(self.MAX_WIDTH, self.MAX_HEIGHT)
        canvas.fill(QColor(240, 240, 240))
        
        painter = QPainter(canvas)
        painter.drawPixmap(self.offset_x, self.offset_y, scaled)
        
        scale_x = self.scaled_width / self.image_width
        scale_y = self.scaled_height / self.image_height
        
        for i, ann in enumerate(self.annotations):
            x1 = ann['x1'] * scale_x + self.offset_x
            y1 = ann['y1'] * scale_y + self.offset_y
            x2 = ann['x2'] * scale_x + self.offset_x
            y2 = ann['y2'] * scale_y + self.offset_y
            
            if i == self.selected_idx:
                painter.setPen(QPen(QColor(255, 0, 0), 3))
            else:
                if self.mode == "CROP":
                    painter.setPen(QPen(QColor(255, 165, 0), 2))
                elif self.needs_review:
                    painter.setPen(QPen(QColor(234, 179, 8), 3))
                elif self.is_preview:
                    painter.setPen(QPen(QColor(249, 115, 22), 3, Qt.DashLine))
                else:
                    painter.setPen(QPen(QColor(0, 255, 0), 2))
            painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            
            if i == self.selected_idx:
                painter.setBrush(QColor(255, 255, 255))
                painter.setPen(QPen(QColor(255, 0, 0), 1))
                for pt in [QPoint(int(x1), int(y1)), QPoint(int(x2), int(y1)), QPoint(int(x1), int(y2)), QPoint(int(x2), int(y2))]:
                    painter.drawRect(pt.x() - self.handle_size//2, pt.y() - self.handle_size//2, self.handle_size, self.handle_size)
                painter.setBrush(Qt.NoBrush)
            
        if self.current_rect:
            painter.setPen(QPen(QColor(0, 0, 255), 2, Qt.DashLine))
            painter.drawRect(self.current_rect)
        painter.end()
        self.image_label.setPixmap(canvas)


    def map_to_image(self, x, y):
        img_x = (x - self.offset_x) * (self.image_width / self.scaled_width)
        img_y = (y - self.offset_y) * (self.image_height / self.scaled_height)
        return max(0, min(img_x, self.image_width)), max(0, min(img_y, self.image_height))


    def keyPressEvent(self, event):
        if event.key() == Qt.Key_S: self.save_and_close()
        elif event.key() == Qt.Key_D: self.next_image()
        elif event.key() == Qt.Key_A: self.prev_image()
        elif event.key() == Qt.Key_X: self.set_add_mode()
        elif event.key() == Qt.Key_C: self.set_crop_mode()
        elif event.key() in [Qt.Key_Delete, Qt.Key_Backspace]:
            if self.selected_idx != -1:
                self.annotations.pop(self.selected_idx)
                self.selected_idx = -1
                self.update_display()
        elif event.key() == Qt.Key_Escape: self.reject()


    def get_handle_at(self, label_pos):
        if self.selected_idx == -1: return None
        scale_x = self.scaled_width / self.image_width
        scale_y = self.scaled_height / self.image_height
        ann = self.annotations[self.selected_idx]
        x1, y1 = ann['x1'] * scale_x + self.offset_x, ann['y1'] * scale_y + self.offset_y
        x2, y2 = ann['x2'] * scale_x + self.offset_x, ann['y2'] * scale_y + self.offset_y
        
        pts = {"TL": (x1, y1), "TR": (x2, y1), "BL": (x1, y2), "BR": (x2, y2)}
        for name, (hx, hy) in pts.items():
            if QRect(int(hx-self.handle_size), int(hy-self.handle_size), self.handle_size * 2, self.handle_size * 2).contains(label_pos):
                return name
        return None


    def get_box_at(self, label_pos):
        scale_x = self.scaled_width / self.image_width
        scale_y = self.scaled_height / self.image_height
        for i in range(len(self.annotations) - 1, -1, -1):
            ann = self.annotations[i]
            x1, y1 = ann['x1'] * scale_x + self.offset_x, ann['y1'] * scale_y + self.offset_y
            x2, y2 = ann['x2'] * scale_x + self.offset_x, ann['y2'] * scale_y + self.offset_y
            if QRect(int(x1-5), int(y1-5), int(x2-x1+10), int(y2-y1+10)).contains(label_pos):
                return i
        return -1


    def mousePressEvent(self, event):
        pos = event.pos()
        label_pos = self.image_label.mapFrom(self, pos)
        
        handle = self.get_handle_at(label_pos)
        if handle:
            self.active_handle = handle
            self.drawing = True
            self.start_pos = label_pos
            self.update_display()
            return


        box_hit = self.get_box_at(label_pos)
        if box_hit != -1:
            self.selected_idx = box_hit
            self.drawing = True
            self.start_pos = label_pos
            self.active_handle = None
            self.update_display()
            return


        if self.mode in ["ADD", "CROP"]:
            self.drawing = True
            self.start_pos = label_pos
            self.current_rect = QRect(label_pos, QSize(0, 0))
            self.selected_idx = -1
        else:
            self.selected_idx = -1
        self.update_display()


    def mouseMoveEvent(self, event):
        pos = event.pos()
        label_pos = self.image_label.mapFrom(self, pos)
        
        if not self.drawing:
            if self.get_handle_at(label_pos): self.image_label.setCursor(Qt.SizeAllCursor)
            elif self.get_box_at(label_pos) != -1: self.image_label.setCursor(Qt.OpenHandCursor)
            elif self.mode in ["ADD", "CROP"]: self.image_label.setCursor(Qt.CrossCursor)
            else: self.image_label.setCursor(Qt.ArrowCursor)


        if not self.drawing: return
        
        if self.current_rect is not None:
            cx = max(self.offset_x, min(label_pos.x(), self.offset_x + self.scaled_width))
            cy = max(self.offset_y, min(label_pos.y(), self.offset_y + self.scaled_height))
            self.current_rect = QRect(self.start_pos, QPoint(cx, cy)).normalized()
        elif self.selected_idx != -1:
            img_x, img_y = self.map_to_image(label_pos.x(), label_pos.y())
            ann = self.annotations[self.selected_idx]
            
            if self.active_handle:
                if "T" in self.active_handle: ann['y1'] = img_y
                if "B" in self.active_handle: ann['y2'] = img_y
                if "L" in self.active_handle: ann['x1'] = img_x
                if "R" in self.active_handle: ann['x2'] = img_x
            else:
                dx = (label_pos.x() - self.start_pos.x()) * (self.image_width / self.scaled_width)
                dy = (label_pos.y() - self.start_pos.y()) * (self.image_height / self.scaled_height)
                
                if ann['x1'] + dx < 0: dx = -ann['x1']
                if ann['x2'] + dx > self.image_width: dx = self.image_width - ann['x2']
                if ann['y1'] + dy < 0: dy = -ann['y1']
                if ann['y2'] + dy > self.image_height: dy = self.image_height - ann['y2']
                
                ann['x1'] += dx; ann['x2'] += dx
                ann['y1'] += dy; ann['y2'] += dy
                self.start_pos = label_pos
        self.update_display()


    def mouseReleaseEvent(self, event):
        if self.drawing:
            if self.current_rect is not None:
                if self.current_rect.width() > 5:
                    x1, y1 = self.map_to_image(self.current_rect.x(), self.current_rect.y())
                    x2, y2 = self.map_to_image(self.current_rect.x() + self.current_rect.width(), self.current_rect.y() + self.current_rect.height())
                    new_ann = {'class':'0', 'x1':x1, 'y1':y1, 'x2':x2, 'y2':y2}
                    if self.mode == "CROP": self.annotations = [new_ann]
                    else: self.annotations.append(new_ann)
                    self.selected_idx = len(self.annotations) - 1
                    if self.mode == "ADD": self.mode = "MOVE"
            
            if self.selected_idx != -1 and self.selected_idx < len(self.annotations):
                ann = self.annotations[self.selected_idx]
                if ann['x1'] > ann['x2']: ann['x1'], ann['x2'] = ann['x2'], ann['x1']
                if ann['y1'] > ann['y2']: ann['y1'], ann['y2'] = ann['y2'], ann['y1']
            
            self.drawing = False
            self.active_handle = None
            self.current_rect = None
            self.update_display()


    def save_and_close(self):
        if self.mode == "CROP":
            if self.selected_idx != -1: self.perform_crop()
            else: QMessageBox.warning(self, "No Crop Area", "Please draw or select a crop area first.")
        else:
            self.save_current_context_changes(explicit=True)
            self.accept()


    def perform_crop(self):
        ann = self.annotations[self.selected_idx]
        try:
            reader = QImageReader(self.image_path)
            reader.setAutoTransform(True)
            full_img = reader.read()
            if full_img.isNull(): raise Exception("Load failed")


            x, y = int(max(0, ann['x1'])), int(max(0, ann['y1']))
            w = int(min(full_img.width() - x, ann['x2'] - ann['x1']))
            h = int(min(full_img.height() - y, ann['y2'] - ann['y1']))
            
            if w <= 0 or h <= 0:
                raise ValueError("Crop area is empty")
            cropped = full_img.copy(x, y, w, h)
            # Back up the original image (and label) before it is overwritten.
            session = safety.edit_session()
            session.backup(self.image_path)
            if cropped.save(self.image_path, quality=95):
                session.mark_modified(self.image_path)
                txt_path = os.path.splitext(self.image_path)[0] + ".txt"
                safety.safe_remove_label(txt_path)
                
                if self.parent_widget:
                    self.parent_widget.load_image()
                    self.parent_widget.load_annotations()
                    self.parent_widget.update()
                
                self.original_pixmap = QPixmap.fromImage(cropped)
                self.image_width = cropped.width()
                self.image_height = cropped.height()
                self.annotations = []
                self.selected_idx = -1
                self.set_add_mode()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Crop failed: {e}")




class ModelAccuracyDialog(QDialog):
    """Model accuracy view embedded in the same desktop annotation tool."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Model Accuracy · Prediction Review")
        self.resize(1000, 650)
        layout = QVBoxLayout(self)
        title = QLabel("Model Accuracy")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)
        hint = QLabel("Load a prediction CSV. Verified Ground Truth columns are preferred; folder labels are marked provisional.")
        hint.setObjectName("muted")
        layout.addWidget(hint)

        controls = QHBoxLayout()
        self.path_entry = QLineEdit()
        self.path_entry.setPlaceholderText("Select all_model_predictions.csv")
        controls.addWidget(self.path_entry, 1)
        browse = QPushButton("Browse CSV")
        browse.clicked.connect(self.browse_csv)
        controls.addWidget(browse)
        load = QPushButton("Calculate Accuracy")
        load.setProperty("role", "primary")
        load.clicked.connect(self.load_csv)
        controls.addWidget(load)
        layout.addLayout(controls)

        self.summary = QLabel("No prediction file loaded")
        self.summary.setObjectName("sectionTitle")
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Image", "Actual", "Predicted", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table, 1)

    def browse_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Prediction CSV", "", "CSV Files (*.csv)")
        if path:
            self.path_entry.setText(path)
            self.load_csv()

    def load_csv(self):
        raw_path = self.path_entry.text().strip()
        if not raw_path or not Path(raw_path).is_file():
            QMessageBox.warning(self, "Prediction CSV", "Please select a valid prediction CSV file.")
            return
        try:
            result = calculate_prediction_csv_accuracy(raw_path)
        except (OSError, ValueError, UnicodeError) as error:
            QMessageBox.critical(self, "Accuracy Error", str(error))
            return
        self.summary.setText(
            f"Total: {result['total']}  ·  Correct: {result['correct']}  ·  "
            f"Incorrect: {result['incorrect']}  ·  Accuracy: {result['accuracy']:.2f}%  ·  "
            f"Detected: {result['detected']}  ·  Detected Accuracy: {result['detected_accuracy']:.2f}%  ·  "
            f"GT: {result['ground_truth_source']}"
        )
        self.table.setRowCount(len(result["rows"]))
        for index, row in enumerate(result["rows"]):
            values = [row["image"], row["actual"], row["predicted"], "Correct" if row["correct"] else "Incorrect"]
            for column, value in enumerate(values):
                self.table.setItem(index, column, QTableWidgetItem(str(value)))


class AnnotationTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Annotation Tool - Grid View")
        self.setStyleSheet(APP_STYLE)
        self.image_dir = ""
        self.image_paths = []
        self.annotation_widgets = []
        self.loading_session_id = 0
        self.current_brand_index = -1
        self.brand_folders = []
        self.review_previews = {}
        self.batch_worker = None
        self.last_auto_manifest = None
        
        self.setMinimumSize(1100, 700)
        self.resize(1500, 940)
        self.setup_ui()
        if DEFAULT_DATASET_PATH is not None:
            self._load_main_directory(DEFAULT_DATASET_PATH)
    
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(14, 12, 14, 10)
        main_layout.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabPosition(QTabWidget.North)
        main_layout.addWidget(self.tabs, 1)

        annotation_page = QWidget()
        annotation_layout = QVBoxLayout(annotation_page)
        annotation_layout.setContentsMargins(0, 8, 0, 0)
        annotation_layout.setSpacing(10)
        
        toolbar = self.create_toolbar()
        annotation_layout.addLayout(toolbar)
        
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.grid_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.grid_scroll.setFrameShape(QFrame.NoFrame)
        
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(12)
        self.grid_layout.setContentsMargins(10, 10, 10, 10)
        self.grid_scroll.setWidget(self.grid_widget)
        annotation_layout.addWidget(self.grid_scroll, 1)
        
        self.nav_toolbar = QHBoxLayout()
        self.setup_navigation_toolbar()
        annotation_layout.addLayout(self.nav_toolbar)

        self.tabs.addTab(annotation_page, "🖊 Annotation Workspace")
        from beviq.ui.quick_tools import AccuracyWidget, DetectionWidget
        from beviq.ui.image_accuracy_tab import ImageAccuracyWidget
        self.detection_view = DetectionWidget(self)
        self.tabs.addTab(self.detection_view, "🔍 Test an Image")
        self.image_accuracy_view = ImageAccuracyWidget(self)
        self.tabs.addTab(self.image_accuracy_view, "🎯 Check Accuracy")
        self.accuracy_view = AccuracyWidget(self)
        self.tabs.addTab(self.accuracy_view, "📄 Check Old CSV")
        self.tabs.setTabToolTip(1, "Drop a photo and see what the model detects")
        self.tabs.setTabToolTip(2, "Measure how often the model is right on a folder of images")
        self.tabs.setTabToolTip(3, "Calculate accuracy from an existing results CSV")
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready · Open a folder to begin annotating")
        
    def create_toolbar(self):
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(7)
        
        # --- MERGED UTILITY CONTROL BUTTON ---
        self.open_pipeline_btn = QPushButton("🚀 Pipeline")
        self.open_pipeline_btn.setToolTip("Open the dataset automation pipeline (clean, rename, sync, crop, transfer, restore)")
        self.open_pipeline_btn.setProperty("role", "primary")
        self.open_pipeline_btn.clicked.connect(self.open_pipeline_dialog)
        toolbar.addWidget(self.open_pipeline_btn)
        
        self.open_brand_btn = QPushButton("📁 Brand Folder")
        self.open_brand_btn.setToolTip("Open a single brand folder")
        self.open_brand_btn.clicked.connect(self.open_brand_directory)
        toolbar.addWidget(self.open_brand_btn)
        
        self.open_main_btn = QPushButton("📂 Main Folder")
        self.open_main_btn.setToolTip("Open a main folder that contains brand folders")
        self.open_main_btn.clicked.connect(self.open_main_directory)
        toolbar.addWidget(self.open_main_btn)

        self.accuracy_btn = QPushButton("📊 Model Accuracy")
        self.accuracy_btn.setProperty("role", "primary")
        self.accuracy_btn.setToolTip("Review model predictions and calculate accuracy in this same tool")
        self.accuracy_btn.clicked.connect(self.open_accuracy_dialog)
        toolbar.addWidget(self.accuracy_btn)
        
        self.save_btn = QPushButton("💾 Save All")
        self.save_btn.setProperty("role", "success")
        self.save_btn.clicked.connect(self.save_all_annotations)
        toolbar.addWidget(self.save_btn)


        self.annotate_all_btn = QPushButton("✨ Annotate for All")
        self.annotate_all_btn.setToolTip(
            "Transfer all manually drawn reference boxes to the remaining "
            "brand images using visual alignment and scale-aware matching."
        )
        self.annotate_all_btn.clicked.connect(self.annotate_for_all)
        self.annotate_all_btn.setProperty("role", "success")
        toolbar.addWidget(self.annotate_all_btn)


        self.undo_auto_btn = QPushButton("↩ Undo Auto")
        self.undo_auto_btn.setToolTip("Undo the last Annotate for All run (edited labels are kept)")
        self.undo_auto_btn.setEnabled(False)
        self.undo_auto_btn.clicked.connect(self.undo_last_auto_annotation)
        toolbar.addWidget(self.undo_auto_btn)
        
        self.clear_btn = QPushButton("🗑️ Clear All")
        self.clear_btn.setProperty("role", "danger")
        self.clear_btn.clicked.connect(self.clear_all_annotations)
        toolbar.addWidget(self.clear_btn)
        
        # Second row: selection, grid size, brand jump and label tools.
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(7)

        self.select_all_btn = QPushButton("✅ Select All")
        self.select_all_btn.clicked.connect(self.select_all_images)
        self.select_all_btn.setShortcut(QKeySequence.SelectAll)
        row2.addWidget(self.select_all_btn)


        self.deselect_all_btn = QPushButton("🔲 Deselect All")
        self.deselect_all_btn.clicked.connect(self.deselect_all_images)
        row2.addWidget(self.deselect_all_btn)

        self.accept_previews_btn = QPushButton("✔ Accept Selected")
        self.accept_previews_btn.setToolTip(
            "On the SELECTED images: save dashed orange boxes and confirm yellow "
            "(needs review) boxes, after you have checked that they are correct")
        self.accept_previews_btn.clicked.connect(self.accept_selected_previews)
        row2.addWidget(self.accept_previews_btn)
        
        row2.addWidget(QLabel("Grid:"))
        self.grid_combo = QComboBox()
        self.grid_combo.addItems(["3x3", "4x4", "5x5", "6x6", "7x7", "8x8", "9x9", "10x10"])
        self.grid_combo.setCurrentText("6x6")
        self.grid_combo.currentTextChanged.connect(self.update_grid)
        self.grid_combo.setToolTip("Choose how many image cards are visible per row")
        row2.addWidget(self.grid_combo)
        
        self.brand_label = QLabel("Class: Brands")
        row2.addWidget(self.brand_label)
        self.brand_combo = QComboBox()
        self.brand_combo.setEditable(True)
        self.brand_combo.setInsertPolicy(QComboBox.NoInsert)
        self.brand_combo.completer().setCompletionMode(QCompleter.PopupCompletion)
        self.brand_combo.completer().setCaseSensitivity(Qt.CaseInsensitive)
        self.brand_combo.setMinimumWidth(250)
        self.brand_combo.setToolTip("Jump directly to a brand folder")
        self.brand_combo.currentIndexChanged.connect(self.on_brand_combo_changed)
        row2.addWidget(self.brand_combo)
        
        self.brand_label.hide()
        self.brand_combo.hide()
        row2.addStretch()
        
        self.image_count_label = QLabel("Images: 0")
        self.image_count_label.setObjectName("muted")
        row2.addWidget(self.image_count_label)
        
        self.delete_labels_btn = QPushButton("❌ Delete Labels (Del)")
        self.delete_labels_btn.clicked.connect(self.delete_selected_labels)
        self.delete_labels_btn.setShortcut(QKeySequence.Delete)
        row2.addWidget(self.delete_labels_btn)


        self.delete_small_labels_btn = QPushButton("🧹 Delete Labels (≤9KB)")
        self.delete_small_labels_btn.clicked.connect(self.delete_labels_small_images)
        row2.addWidget(self.delete_small_labels_btn)


        rows = QVBoxLayout()
        rows.setSpacing(6)
        toolbar.addStretch()
        rows.addLayout(toolbar)
        rows.addLayout(row2)
        return rows


    def open_pipeline_dialog(self):
        """Displays the execution dashboard view natively inside the main PyQt thread."""
        dialog = PipelineControlDialog(self)
        dialog.exec_()

    def open_accuracy_dialog(self):
        """Switch to the integrated model accuracy workspace."""
        self.tabs.setCurrentWidget(self.accuracy_view)
    
    def setup_navigation_toolbar(self):
        self.nav_toolbar.setContentsMargins(0, 0, 0, 0)
        self.hide_navigation_toolbar()
        
        self.prev_brand_btn = QPushButton("◀ Previous Brand")
        self.prev_brand_btn.clicked.connect(self.previous_brand)
        self.nav_toolbar.addWidget(self.prev_brand_btn)
        self.nav_toolbar.addStretch()
        
        self.current_brand_label = QLabel("Current Brand: None")
        self.current_brand_label.setAlignment(Qt.AlignCenter)
        self.nav_toolbar.addWidget(self.current_brand_label)
        self.nav_toolbar.addStretch()
        
        self.next_brand_btn = QPushButton("Next Brand ▶")
        self.next_brand_btn.clicked.connect(self.next_brand)
        self.nav_toolbar.addWidget(self.next_brand_btn)
    
    def on_brand_combo_changed(self, index):
        if index >= 0 and index < len(self.brand_folders) and index != self.current_brand_index:
            self.save_all_annotations()
            self.current_brand_index = index
            self.load_current_brand()


    def show_navigation_toolbar(self):
        self.nav_toolbar.setContentsMargins(5, 5, 5, 5)
        for i in range(self.nav_toolbar.count()):
            widget = self.nav_toolbar.itemAt(i).widget()
            if widget: widget.show()
    
    def hide_navigation_toolbar(self):
        self.nav_toolbar.setContentsMargins(0, 0, 0, 0)
        for i in range(self.nav_toolbar.count()):
            widget = self.nav_toolbar.itemAt(i).widget()
            if widget: widget.hide()
    
    def open_brand_directory(self):
        start_path = str(
            DEFAULT_DATASET_PATH if DEFAULT_DATASET_PATH is not None
            else (self.image_dir or Path.home())
        )
        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Brand Folder", start_path
        )
        if dir_path:
            self.hide_navigation_toolbar()
            self.brand_label.hide()
            self.brand_combo.hide()
            self.image_dir = dir_path
            self.load_images()
            self.status_bar.showMessage(f"Loaded brand folder: {os.path.basename(dir_path)}")
    
    def open_main_directory(self):
        start_path = str(
            DEFAULT_DATASET_PATH if DEFAULT_DATASET_PATH is not None else Path.home()
        )
        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Main Folder (contains brand folders)", start_path
        )
        if dir_path:
            self._load_main_directory(Path(dir_path))


    def _load_main_directory(self, directory):
        directory = Path(directory)
        self.brand_folders = sorted(
            str(item) for item in directory.iterdir() if item.is_dir()
        )
        if not self.brand_folders:
            QMessageBox.warning(
                self, "No Brand Folders",
                f"The selected folder has no brand subdirectories:\n{directory}"
            )
            return


        self.show_navigation_toolbar()
        self.brand_label.show()
        self.brand_combo.show()
        self.brand_combo.blockSignals(True)
        self.brand_combo.clear()
        self.brand_combo.addItems([Path(folder).name for folder in self.brand_folders])
        self.brand_combo.blockSignals(False)
        self.current_brand_index = 0
        self.load_current_brand()
    
    def load_current_brand(self):
        if 0 <= self.current_brand_index < len(self.brand_folders):
            brand_path = self.brand_folders[self.current_brand_index]
            self.image_dir = brand_path
            extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
            try:
                files = sorted(os.listdir(self.image_dir))
                self.image_paths = [os.path.join(self.image_dir, f) for f in files if f.lower().endswith(extensions)]
            except Exception as e:
                self.image_paths = []
                self.status_bar.showMessage(f"Error scanning: {e}")


            brand_name = os.path.basename(brand_path)
            self.current_brand_label.setText(f"Current Brand: {brand_name} ({self.current_brand_index + 1}/{len(self.brand_folders)})")
            
            self.brand_combo.blockSignals(True)
            self.brand_combo.setCurrentIndex(self.current_brand_index)
            self.brand_combo.blockSignals(False)


            self.prev_brand_btn.setEnabled(self.current_brand_index > 0)
            self.next_brand_btn.setEnabled(self.current_brand_index < len(self.brand_folders) - 1)
            self.status_bar.showMessage(f"Loading brand: {brand_name}...")
            QApplication.processEvents()
            self.load_page()
    
    def previous_brand(self):
        if self.current_brand_index > 0:
            self.save_all_annotations()
            self.current_brand_index -= 1
            self.load_current_brand()
    
    def next_brand(self):
        if self.current_brand_index < len(self.brand_folders) - 1:
            self.save_all_annotations()
            self.current_brand_index += 1
            self.load_current_brand()
    
    def load_page(self):
        self.loading_session_id += 1
        current_session = self.loading_session_id


        for widget in self.annotation_widgets: widget.deleteLater()
        self.annotation_widgets.clear()
        
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget(): item.widget().setParent(None)
        
        self.image_count_label.setText(f"0 / {len(self.image_paths)}")
        page_images = self.image_paths
        cols = int(self.grid_combo.currentText().split('x')[0])
        
        viewport_width = self.grid_scroll.viewport().width()
        spacing = self.grid_layout.spacing()
        margins = self.grid_layout.contentsMargins()
        total_spacing = (cols - 1) * spacing + margins.left() + margins.right()
        if viewport_width < 100: viewport_width = self.width() - 40
        widget_size = max(100, (viewport_width - total_spacing - 25) // cols)
        
        review_keys = labels_needing_review(
            self.image_dir, Path(__file__).resolve().parent / "validation_reports")
        for i, img_path in enumerate(page_images):
            if self.loading_session_id != current_session: return
            widget = AnnotationWidget(img_path, target_size=widget_size, parent=self)
            if not os.path.exists(os.path.splitext(img_path)[0] + ".txt"):
                widget.annotations = [
                    annotation.copy()
                    for annotation in self.review_previews.get(_path_key(img_path), [])
                ]
                widget.is_preview = bool(widget.annotations)
            else:
                widget.needs_review = _path_key(os.path.splitext(img_path)[0] + ".txt") in review_keys
            widget.annotationChanged.connect(self.on_widget_selected)
            self.annotation_widgets.append(widget)
            
            row, col = i // cols, i % cols
            self.grid_layout.addWidget(widget, row, col)
            
            if i % 5 == 0:
                QApplication.processEvents()
                self.image_count_label.setText(f"{i + 1} / {len(self.image_paths)}")


        self.grid_widget.update()
        self.image_count_label.setText(f"{len(self.image_paths)} / {len(self.image_paths)}")
        self._refresh_undo_state()

    def _refresh_undo_state(self):
        """Enable Undo Auto for the newest run in this folder that can still be undone.

        Works across restarts: the undo manifests live in validation_reports/.
        """
        if self.batch_worker is not None or not self.image_dir:
            return
        report_directory = Path(__file__).resolve().parent / "validation_reports"
        folder = Path(self.image_dir).resolve()
        self.last_auto_manifest = None
        for manifest_path in sorted(report_directory.glob("*.undo.json"), reverse=True):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if Path(manifest.get("brand_folder", "")).resolve() != folder:
                    continue
                undoable = any(
                    Path(e["label_path"]).is_file()
                    and _label_sha256(e["label_path"]) == e["sha256"]
                    for e in manifest.get("generated", []))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if undoable:
                self.last_auto_manifest = str(manifest_path)
                break
        self.undo_auto_btn.setEnabled(self.last_auto_manifest is not None)
        self.undo_auto_btn.setToolTip(
            f"Undo the auto-annotation run {Path(self.last_auto_manifest).stem} "
            "(labels you edited afterwards are kept)" if self.last_auto_manifest
            else "No auto-annotation run in this folder can be undone")


    def load_images(self):
        self.status_bar.showMessage("Loading images...")
        QApplication.processEvents()
        for widget in self.annotation_widgets: widget.deleteLater()
        self.annotation_widgets.clear()


        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
        files = sorted(os.listdir(self.image_dir))
        self.image_paths = [os.path.join(self.image_dir, f) for f in files if f.lower().endswith(extensions)]
        self.load_page()
        self.status_bar.showMessage(f"Loaded {len(self.image_paths)} images")


    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_widget_sizes()


    def update_widget_sizes(self):
        if not self.annotation_widgets: return
        viewport_width = self.grid_scroll.viewport().width()
        if viewport_width < 100: return
            
        cols = int(self.grid_combo.currentText().split('x')[0])
        spacing = self.grid_layout.spacing()
        margins = self.grid_layout.contentsMargins()
        total_spacing = (cols - 1) * spacing + margins.left() + margins.right()
        widget_size = max(100, (viewport_width - total_spacing - 25) // cols)
        
        for widget in self.annotation_widgets:
            if widget.width() != widget_size: widget.setFixedSize(widget_size, widget_size)


    def update_grid(self):
        for widget in self.annotation_widgets: self.grid_layout.removeWidget(widget)
        self.update_widget_sizes()
        cols = int(self.grid_combo.currentText().split('x')[0])
        for i, widget in enumerate(self.annotation_widgets):
            self.grid_layout.addWidget(widget, i // cols, i % cols)
        self.grid_widget.update()
    
    def on_widget_selected(self, image_path, annotations):
        selected_count = len([w for w in self.annotation_widgets if w.selected])
        self.status_bar.showMessage(f"Selected: {os.path.basename(image_path)} ({selected_count} total selected)")


    def select_all_images(self):
        for widget in self.annotation_widgets:
            widget.selected = True
            widget.update()
        self.status_bar.showMessage(f"Selected all {len(self.annotation_widgets)} images.")


    def deselect_all_images(self):
        for widget in self.annotation_widgets:
            widget.selected = False
            widget.update()
        self.status_bar.showMessage("Deselected all images.")


    def accept_selected_previews(self):
        """Human approval: save orange previews and clear yellow review marks."""
        selected = [w for w in self.annotation_widgets if w.selected]
        previews = [w for w in selected if getattr(w, "is_preview", False) and w.annotations]
        reviews = [w for w in selected if getattr(w, "needs_review", False)]
        if not previews and not reviews:
            QMessageBox.information(
                self, "Accept Selected",
                "Select images whose dashed orange (unsaved) or yellow (needs review) "
                "boxes are correct, then click Accept Selected.")
            return
        saved = 0
        for widget in previews:
            widget.is_dirty = True
            if widget.save_annotations():
                saved += 1
        marked = mark_labels_reviewed(
            [os.path.splitext(w.image_path)[0] + ".txt" for w in reviews],
            Path(__file__).resolve().parent / "validation_reports")
        for widget in previews + reviews:
            widget.needs_review = False
            widget.selected = False
            widget.update()
        self.status_bar.showMessage(
            f"Accepted {saved} preview(s) and confirmed {marked} yellow box(es) "
            f"({len(selected) - len(previews) - len(reviews)} selected image(s) needed nothing).")

    def delete_selected_labels(self):
        selected_widgets = [w for w in self.annotation_widgets if w.selected]
        if not selected_widgets:
            QMessageBox.warning(self, "No Selection", "Please select one or more images first.")
            return


        msg = f"Delete annotation for:\n{os.path.basename(selected_widgets[0].image_path)} ?" if len(selected_widgets) == 1 else f"Delete annotations for {len(selected_widgets)} selected images?"
        msg += "\n\nLabel files are backed up and can be restored from the pipeline dialog."
        reply = QMessageBox.question(self, "Delete Labels", msg, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes: return


        deleted_count = 0
        for widget in selected_widgets:
            txt_path = os.path.splitext(widget.image_path)[0] + ".txt"
            widget.annotations = []
            widget.is_dirty = False
            widget.selected = False
            self.review_previews.pop(_path_key(widget.image_path), None)
            try:
                if safety.safe_remove_label(txt_path):
                    deleted_count += 1
            except OSError as e:
                print(f"Error deleting {txt_path}: {e}")
            widget.update()
        self.status_bar.showMessage(
            f"Deleted {deleted_count} annotation files (backed up: {safety.edit_session().manifest_path})")


    def delete_labels_small_images(self):
        if not self.image_dir or not os.path.isdir(self.image_dir):
            QMessageBox.warning(self, "No Folder", "Please open a folder first.")
            return


        SIZE_LIMIT_BYTES = 9 * 1024
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
        targets = []
        for f in os.listdir(self.image_dir):
            if not f.lower().endswith(extensions): continue
            img_path = os.path.join(self.image_dir, f)
            try:
                if os.path.getsize(img_path) <= SIZE_LIMIT_BYTES:
                    txt_path = os.path.splitext(img_path)[0] + '.txt'
                    if os.path.exists(txt_path): targets.append((img_path, txt_path))
            except: pass


        if not targets:
            QMessageBox.information(self, "Nothing to Delete", "No annotation (.txt) files found for images ≤ 9 KB.")
            return


        reply = QMessageBox.question(self, "Delete Labels", f"Found {len(targets)} image(s) ≤ 9 KB with labels. Delete their .txt files?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes: return


        deleted_count, fail_count = 0, 0
        deleted_paths = set()
        for img_path, txt_path in targets:
            try:
                if safety.safe_remove_label(txt_path):
                    deleted_count += 1
                    deleted_paths.add(img_path)
            except OSError as e:
                print(f"Error deleting {txt_path}: {e}")
                fail_count += 1


        for widget in self.annotation_widgets:
            if widget.image_path in deleted_paths:
                widget.annotations = []
                widget.is_dirty = False
                widget.update()
        self.status_bar.showMessage(f"Deleted {deleted_count} files. (Failed: {fail_count})")




    def _annotate_for_all_cancelled(self, reason):
        self.status_bar.showMessage(f"Annotate for All not started: {reason}")

    def annotate_for_all(self):
        """Copy the reference image's box(es) onto the other images of this brand folder."""
        if not self.image_dir or not os.path.isdir(self.image_dir):
            QMessageBox.warning(self, "No Brand Folder", "Open a brand folder first.")
            return
        if self.batch_worker is not None:
            QMessageBox.information(self, "Batch Running", "An annotation batch is already running.")
            return

        # 1. Reference image: the selected annotated image, the only annotated
        #    image, or the user's choice.
        candidates = [
            w for w in self.annotation_widgets
            if w.annotations and os.path.isfile(w.image_path)
        ]
        if not candidates:
            QMessageBox.warning(
                self, "Reference Required",
                "Annotate for All copies your box from one reference image to the "
                "other images in this brand folder.\n\n"
                "1. Double-click one image.\n"
                "2. Press X and draw a box around the brand name/logo.\n"
                "3. Press S to save, then click Annotate for All again."
            )
            self._annotate_for_all_cancelled("no annotated reference image")
            return
        selected = [w for w in candidates if w.selected]
        if len(selected) == 1:
            reference = selected[0]
        elif len(candidates) == 1:
            reference = candidates[0]
        else:
            names = [os.path.basename(w.image_path) for w in candidates]
            chosen, ok = QInputDialog.getItem(
                self, "Choose Reference Image",
                "Several images have boxes. Which one is the reference?\n"
                "(Tip: select the reference image in the grid to skip this step.)",
                names, 0, False
            )
            if not ok:
                self._annotate_for_all_cancelled("cancelled")
                return
            reference = candidates[names.index(chosen)]
        chosen = os.path.basename(reference.image_path)

        # 2. Which images still need labels? Existing labels are never overwritten.
        image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
        targets = [
            p for p in sorted(Path(self.image_dir).iterdir())
            if p.is_file() and p.suffix.lower() in image_exts
            and p.resolve() != Path(reference.image_path).resolve()
        ]
        unlabeled = [p for p in targets if not p.with_suffix(".txt").exists()]
        report_directory = Path(__file__).resolve().parent / "validation_reports"
        auto_labels = find_unedited_auto_labels(self.image_dir, report_directory)
        replaceable = [p for p in targets
                       if p.with_suffix(".txt").exists()
                       and _path_key(p.with_suffix(".txt")) in auto_labels]
        replace_keys = set()
        if replaceable:
            answer = QMessageBox.question(
                self, "Replace Earlier Auto Boxes?",
                f"{len(replaceable)} image(s) have boxes from an earlier Annotate for All "
                "run that you have not edited.\n\n"
                "Replace them using the current reference box?\n"
                "• Labels you drew or edited by hand are never touched.\n"
                "• If a new match is weak, the earlier box is kept.\n"
                "• Replaced boxes are backed up; 'Undo Auto' restores them.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if answer == QMessageBox.Yes:
                replace_keys = {_path_key(p.with_suffix(".txt")) for p in replaceable}
        if not unlabeled and not replace_keys:
            QMessageBox.information(
                self, "Nothing to Annotate",
                f"All {len(targets)} other image(s) in this folder already have label "
                "files, and labels you made or edited are never overwritten.\n\n"
                "To re-annotate some images, select them and use 'Delete Labels' "
                "first (deleted labels are backed up)."
            )
            self._annotate_for_all_cancelled("every other image already has a label")
            return

        # 3. What does the reference box show?
        mode, ok = QInputDialog.getItem(
            self, "Annotate for All",
            f"Reference: {chosen} ({len(reference.annotations)} box(es))\n"
            "What does the reference box contain?",
            ["Name + Symbol (one box per item, kept separate)", "Name Only",
             "Symbol Only"], 0, False
        )
        if not ok:
            self._annotate_for_all_cancelled("cancelled")
            return
        mode = mode.split(" (")[0]
        reference.save_annotations()
        reference_annotations = annotations_for_mode(
            reference.annotations, mode,
            (reference.image_width, reference.image_height))
        if not reference_annotations:
            QMessageBox.warning(
                self, "Reference Box Problem",
                f"'{mode}' needs exactly ONE valid box on {chosen} "
                f"(it has {len(reference.annotations)}).\n\n"
                "Keep one box around the target (delete extra boxes with Delete), "
                "or choose 'Name + Symbol' to copy several boxes (each kept separate)."
            )
            self._annotate_for_all_cancelled("reference box does not fit the chosen mode")
            return

        try:
            report_directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            QMessageBox.critical(
                self, "Report Folder Error",
                f"Could not create the report folder: {error}"
            )
            return
        report_path = str(report_directory / (
            f"{Path(self.image_dir).name}annotate_for_all"
            f"{time.strftime('%Y%m%d_%H%M%S')}_"
            f"{int(time.time() * 1000) % 1000:03d}.csv"
        ))

        scope = self._ask_annotate_scope(
            f"Copy the {mode} box from {chosen} to {len(unlabeled)} unlabeled image(s)"
            + (f" and replace {len(replace_keys)} earlier auto box(es)" if replace_keys else "")
            + f" in '{Path(self.image_dir).name}'?\n\n"
            "• Annotate ALL: every image gets a box. Confident matches are green; "
            "weak matches are saved too and marked YELLOW for you to check.\n"
            "• Only confident: weak matches stay as orange previews (not saved).\n\n"
            f"{len(targets) - len(unlabeled) - len(replace_keys)} image(s) with other "
            "existing labels are skipped. '↩ Undo Auto' removes everything this run creates."
        )
        if scope is None:
            self._annotate_for_all_cancelled("cancelled")
            return

        self.annotate_all_btn.setEnabled(False)
        self.status_bar.showMessage("Annotate for All: matching reference image...")
        self.batch_worker = AnnotationBatchWorker(
            self.image_dir, reference.image_path, targets, None,
            EXPERIMENTAL_ALIGNMENT_AUTO_SAVE_SCORE, mode, report_path, self,
            reference_annotations=reference_annotations,
            use_reference_transfer=True,
            replaceable_labels=replace_keys,
            save_weak=(scope == "all"),
        )
        self.batch_worker.progress.connect(self._on_annotation_progress)
        self.batch_worker.completed.connect(self._on_annotation_batch_completed)
        self.batch_worker.failed.connect(self._on_annotation_batch_failed)
        self.batch_worker.start()


    def _ask_annotate_scope(self, text):
        """Return 'all', 'confident' or None (cancel)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Start Annotate for All?")
        box.setText(text)
        all_button = box.addButton("Annotate ALL (weak = yellow)", QMessageBox.AcceptRole)
        confident_button = box.addButton("Only confident", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.setDefaultButton(all_button)
        box.exec_()
        clicked = box.clickedButton()
        return "all" if clicked is all_button else "confident" if clicked is confident_button else None

    def _on_annotation_progress(self, current, total, filename):
        self.status_bar.showMessage(
            f"Annotate for All: {current}/{total} - {filename}"
        )


    def _on_annotation_batch_completed(self, result):
        worker = self.batch_worker
        self.batch_worker = None
        self.annotate_all_btn.setEnabled(True)
        if worker is not None:
            worker.deleteLater()


        self.review_previews.update(result["previews"])
        self.last_auto_manifest = result["manifest_path"]
        self.undo_auto_btn.setEnabled(True)
        if os.path.normcase(os.path.abspath(self.image_dir)) == os.path.normcase(
            os.path.abspath(result["brand_folder"])
        ):
            self.load_page()


        counts = result["counts"]
        summary = (
            "Method: reference-guided visual alignment and multi-scale matching "
            "(match score, not detector confidence)\n"
            f"Mode: {result['mode']}\n"
            f"Total images (including reference): {result['total_images']}\n"
            f"Successfully annotated: {counts['success']}\n"
            f"Skipped (existing labels): {counts['skipped_existing']}\n"
            f"Saved but needs review (yellow): {counts.get('needs_review', 0)}\n"
            f"Weak alignment (preview only): {counts['low_confidence']}\n"
            f"Missing detections: {counts['missing']}\n"
            f"Failed images: {counts['failed']}\n"
            f"Processing time: {result['processing_seconds']:.1f} seconds\n\n"
            f"CSV report: {result['report_path']}\n\n"
            "Green boxes: confident and saved. Yellow boxes: saved, but please check "
            "them. Dashed orange: not saved yet. Select correct yellow/orange images and "
            "click '✔ Accept Selected', or double-click an image, fix the box and press S.\n"
            "Review generated boxes before using these labels for training."
        )
        self.status_bar.showMessage(
            f"Annotate for All complete | {counts['success']} saved, "
            f"{counts.get('needs_review', 0)} saved for review (yellow), "
            f"{counts['low_confidence']} for review, {counts['missing']} missing, "
            f"{counts['failed']} failed"
        )
        QMessageBox.information(self, "Annotate for All - Summary", summary)


    def _on_annotation_batch_failed(self, message):
        worker = self.batch_worker
        self.batch_worker = None
        self.annotate_all_btn.setEnabled(True)
        if worker is not None:
            worker.deleteLater()
        QMessageBox.critical(self, "Annotate for All Failed", message)
        self.status_bar.showMessage("Annotate for All failed")


    def undo_last_auto_annotation(self):
        if not self.last_auto_manifest or not os.path.isfile(self.last_auto_manifest):
            QMessageBox.information(self, "Undo Auto Annotation", "No undo manifest is available.")
            self.undo_auto_btn.setEnabled(False)
            return
        try:
            with open(self.last_auto_manifest, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            brand_folder = Path(manifest["brand_folder"]).resolve()
            removed, preserved = 0, 0
            session = safety.SafetySession("undo auto annotation")
            for entry in manifest.get("generated", []):
                label_path = Path(entry["label_path"]).resolve()
                if label_path.parent != brand_folder or not label_path.is_file():
                    preserved += 1
                    continue
                if _label_sha256(label_path) != entry["sha256"]:
                    preserved += 1
                    continue
                backup = entry.get("backup")
                if backup and Path(backup).is_file():
                    # This run replaced an earlier auto label: put the old one back.
                    session.write_text(label_path, Path(backup).read_text(encoding="utf-8"))
                else:
                    session.delete(label_path)
                removed += 1
            session.finish()
            self.review_previews.clear()
            if os.path.isdir(self.image_dir):
                self.load_page()
            QMessageBox.information(
                self, "Undo Auto Annotation",
                f"Undid {removed} unchanged generated label(s).\n"
                f"Preserved {preserved} missing, moved, or edited label(s)."
            )
            self._refresh_undo_state()   # an older run may still be undoable
        except (OSError, ValueError, KeyError, TypeError) as error:
            QMessageBox.critical(self, "Undo Auto Annotation Failed", str(error))


    def save_all_annotations(self):
        saved_count = sum(1 for w in self.annotation_widgets if w.save_annotations())
        self.status_bar.showMessage(f"Saved annotations for {saved_count} images")
    
    def clear_all_annotations(self):
        reply = QMessageBox.question(
            self, 'Clear All',
            f'Clear the boxes on all {len(self.annotation_widgets)} images in this view?\n\n'
            'Their label files will be removed when you save, switch brand or close. '
            'Removed labels are backed up and can be restored.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            for widget in self.annotation_widgets: widget.clear_annotations()
            self.review_previews.clear()
            self.status_bar.showMessage("All annotations cleared")
    
    def closeEvent(self, event):
        if self.batch_worker is not None and self.batch_worker.isRunning():
            QMessageBox.warning(
                self, "Annotation Batch Running",
                "Wait for Annotate for All to finish before closing the application."
            )
            event.ignore()
            return
        self.save_all_annotations()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnnotationTool()
    window.show()
    sys.exit(app.exec_())
