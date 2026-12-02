"""Model Accuracy and Image Detection tabs for the Grid Tool (annotation_core.py)."""

from __future__ import annotations

import csv
import os
import threading
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QSplitter, QTabWidget,
                             QVBoxLayout, QWidget)

from beviq.core.image_io import IMAGE_EXTENSIONS, read_image, write_image
from beviq.core.settings import PROJECT_ROOT, load_settings, save_settings
from beviq.prediction_accuracy import evaluate_csv, write_report
from .common import Bridge, button, fill_table, make_table, row

KNOWN_BEST = Path(r"C:\Users\ANUVAB MOHANTY\Downloads\New folder\New folder\best.pt")


def _default_model(key: str) -> str:
    saved = load_settings().get(key)
    if saved and Path(saved).is_file():
        return saved
    for candidate in (KNOWN_BEST, PROJECT_ROOT / "models" / "yolo11n.pt"):
        if candidate.is_file():
            return str(candidate)
    return ""


def _remember(key: str, value: str) -> None:
    settings = load_settings()
    settings[key] = value
    save_settings(settings)


def _browse_file(parent, line: QLineEdit, title: str, pattern: str, key: str | None = None):
    path, _ = QFileDialog.getOpenFileName(parent, title, str(Path(line.text()).parent) if line.text() else "", pattern)
    if path:
        line.setText(os.path.normpath(path))
        if key:
            _remember(key, line.text())


def _pixmap(bgr) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


# ================================================================= accuracy
class AccuracyWidget(QWidget):
    """Accuracy of a prediction CSV, split into trained / untrained brands."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.report = None
        lay = QVBoxLayout(self)
        heading = QLabel("Model Accuracy")
        heading.setObjectName("sectionTitle")
        lay.addWidget(heading)
        note = QLabel("Load a prediction CSV (e.g. all_model_predictions.csv). If its 'true' column is generic "
                      "(every row 'images'), the true brand is taken from each image's brand folder. Add the model "
                      "to separate brands it was trained on from brands it has never seen.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        self.csv_path = QLineEdit(load_settings().get("accuracy_csv", ""))
        self.csv_path.setPlaceholderText("Prediction CSV…")
        self.model_path = QLineEdit(_default_model("accuracy_model"))
        self.model_path.setPlaceholderText("Model .pt (optional, to check which brands it knows)")
        lay.addWidget(row("CSV:", self.csv_path, button("Browse", lambda: _browse_file(
            self, self.csv_path, "Prediction CSV", "CSV (*.csv)", "accuracy_csv"))))
        lay.addWidget(row("Model:", self.model_path, button("Browse", lambda: _browse_file(
            self, self.model_path, "Model", "YOLO model (*.pt)", "accuracy_model")),
            button("📊 Calculate accuracy", self.calculate, "primary"),
            button("Export per-brand CSV…", self.export)))
        self.summary = QLabel("No CSV loaded")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        lay.addWidget(self.summary)
        tabs = QTabWidget()
        brand_box = QWidget()
        brand_lay = QVBoxLayout(brand_box)
        self.brand_filter = QComboBox()
        self.brand_filter.addItems(["All brands", "Trained brands (in model)", "Not in model",
                                    "Below 100% accuracy", "Has wrong detections"])
        self.brand_filter.currentIndexChanged.connect(self._fill)
        brand_lay.addWidget(row("Show:", self.brand_filter, None))
        self.brand_table = make_table(["Brand", "In model", "Images", "Detected", "Correct", "Accuracy",
                                       "Most confused with"])
        brand_lay.addWidget(self.brand_table)
        self.image_table = make_table(["Image", "True brand", "Predicted", "Confidence", "Result"])
        tabs.addTab(brand_box, "Per brand")
        tabs.addTab(self.image_table, "Per image")
        lay.addWidget(tabs, 1)

    def calculate(self):
        path = self.csv_path.text().strip()
        if not Path(path).is_file():
            QMessageBox.warning(self, "Accuracy", "Select a prediction CSV first.")
            return
        _remember("accuracy_csv", path)
        classes = None
        model = self.model_path.text().strip()
        if model:
            try:
                from beviq.ai.models import class_names, load_yolo
                classes = list(class_names(load_yolo(model)).values())
            except Exception as exc:
                QMessageBox.warning(self, "Accuracy", f"Could not read model classes: {exc}")
        try:
            self.report = evaluate_csv(path, classes)
        except Exception as exc:
            QMessageBox.critical(self, "Accuracy", str(exc))
            return
        r = self.report

        def line(label, s):
            return (f"<tr><td><b>{label}</b></td><td>{s['images']}</td><td>{s['detected']}</td>"
                    f"<td>{s['correct']}</td><td>{s['wrong_brand']}</td><td>{s['no_detection']}</td>"
                    f"<td><b>{s['accuracy']:.1%}</b></td><td>{s['precision_on_detected']:.1%}</td></tr>")
        html = (f"Ground truth: <b>{r['ground_truth_source']}</b> · {r['rows']} rows · {r['brands']} brands"
                "<table cellspacing=6><tr><th></th><th>Images</th><th>Detected</th><th>Correct</th>"
                "<th>Wrong brand</th><th>No detection</th><th>Accuracy</th><th>Precision</th></tr>"
                + line("All brands", r["overall"]))
        if "trained_brands" in r:
            html += line(f"Trained brands ({r['trained_brand_count']})", r["trained_brands"])
            u = r["untrained_brands"]
            html += (f"<tr><td><b>Not in model ({r['untrained_brand_count']})</b></td><td>{u['images']}</td>"
                     f"<td>{u['detected']}</td><td>–</td><td>{u['wrong_brand']}</td><td>{u['no_detection']}</td>"
                     f"<td colspan=2>{u['no_detection'] / u['images'] if u['images'] else 0:.1%} correctly "
                     "'no detection'</td></tr>")
        html += "</table>"
        if r.get("trained_brands", {}).get("accuracy") == 1.0:
            html += ("<i>100% on trained brands: if these images were also used for training, test on "
                     "new photos for a true accuracy.</i>")
        self.summary.setText(html)
        self._fill()
        fill_table(self.image_table, [[i["image"], i["truth"], i["prediction"],
                                       f"{i['confidence']:.3f}" if i["detected"] else "",
                                       "Correct" if i["correct"] else ("Wrong brand" if i["detected"] else "No detection")]
                                      for i in r["results"]])

    def _fill(self):
        if not self.report:
            return
        mode = self.brand_filter.currentIndex()
        rows = []
        for b in self.report["per_brand"]:
            if mode == 1 and not b["in_model"] or mode == 2 and b["in_model"] is not False:
                continue
            if mode == 3 and b["accuracy"] >= 1 or mode == 4 and not b["most_confused_with"]:
                continue
            rows.append([b["brand"], "" if b["in_model"] is None else ("Yes" if b["in_model"] else "No"),
                         b["images"], b["detected"], b["correct"], f"{b['accuracy']:.1%}", b["most_confused_with"]])
        fill_table(self.brand_table, rows)

    def export(self):
        if not self.report:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save per-brand report", "accuracy_per_brand.csv", "CSV (*.csv)")
        if path:
            write_report(self.report, path)
            QMessageBox.information(self, "Export", f"Saved {path}")


# ================================================================ detection
class DetectionWidget(QWidget):
    """Roboflow-style 'try the model': drop images, see every detection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.results: dict[str, list[dict]] = {}
        self.errors: dict[str, str] = {}
        self.order: list[str] = []
        self.current = None
        lay = QVBoxLayout(self)
        heading = QLabel("Image Detection")
        heading.setObjectName("sectionTitle")
        lay.addWidget(heading)
        hint = QLabel("Drag & drop images or a folder here, or use the buttons. Every detection is shown with "
                      "its class, confidence and box. Original images are never changed.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.model_path = QLineEdit(_default_model("detect_model"))
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(float(load_settings().get("detect_conf", 0.25)))
        self.model_info = QLabel()
        self.model_info.setObjectName("muted")
        lay.addWidget(row("Model:", self.model_path, button("Browse", self._browse_model), "Confidence:", self.conf,
                          button("📂 Open images…", self._open_images, "primary"),
                          button("🗂 Open folder…", self._open_folder), button("↻ Re-run", self._rerun),
                          button("Clear", self._clear)))
        lay.addWidget(self.model_info)
        split = QSplitter()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._show)
        split.addWidget(self.list)
        self.view = QLabel("Drop images here")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(500, 400)
        self.view.setStyleSheet("background:#e2e8f0; border:1px dashed #94a3b8; border-radius:8px;")
        split.addWidget(self.view)
        side = QWidget()
        side_lay = QVBoxLayout(side)
        self.top = QLabel()
        self.top.setWordWrap(True)
        self.top.setTextFormat(Qt.RichText)
        self.table = make_table(["#", "Class ID", "Class", "Confidence", "x1", "y1", "x2", "y2"])
        side_lay.addWidget(self.top)
        side_lay.addWidget(self.table, 1)
        side_lay.addWidget(row(button("💾 Save annotated image…", self._save_image),
                               button("Export results CSV…", self._export_csv)))
        side_lay.addWidget(row(button("Save YOLO labels to folder…", self._save_labels), None))
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 4)
        split.setStretchFactor(2, 2)
        lay.addWidget(split, 1)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        self._update_model_info()

    # ------------------------------------------------------------- input
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_paths([u.toLocalFile() for u in event.mimeData().urls()])

    def _open_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Images", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)")
        self.add_paths(files)

    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder with images")
        if folder:
            self.add_paths([folder])

    def _browse_model(self):
        _browse_file(self, self.model_path, "Model", "YOLO model (*.pt *.onnx)", "detect_model")
        self._update_model_info()

    def _update_model_info(self):
        path = self.model_path.text().strip()
        if not path or not Path(path).is_file():
            self.model_info.setText("Select a YOLO model (.pt).")
            return
        try:
            from beviq.ai.models import class_names, load_yolo
            names = class_names(load_yolo(path))
            self.model_info.setText(f"{Path(path).name}: {len(names)} classes "
                                    f"({', '.join(str(n) for n in list(names.values())[:8])}…)")
        except Exception as exc:
            self.model_info.setText(f"Cannot load model: {exc}")

    def add_paths(self, paths):
        files = []
        for p in paths:
            p = Path(p)
            if p.is_dir():
                files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)
            elif p.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(p)
        new = [str(f) for f in files if str(f) not in self.results]
        if new:
            self._run(new)

    def _rerun(self):
        paths = list(self.order)
        self.results.clear()
        self.errors.clear()
        self.order.clear()
        self.list.clear()
        if paths:
            self._run(paths)

    def _clear(self):
        self.results.clear()
        self.errors.clear()
        self.order.clear()
        self.list.clear()
        self.table.setRowCount(0)
        self.view.setText("Drop images here")
        self.top.setText("")

    # ------------------------------------------------------------ detect
    def _run(self, paths):
        model_path = self.model_path.text().strip()
        if not Path(model_path).is_file():
            QMessageBox.warning(self, "Image Detection", "Select a YOLO model first.")
            return
        _remember("detect_model", model_path)
        _remember("detect_conf", self.conf.value())
        conf = self.conf.value()
        self.progress.setVisible(True)
        self.progress.setRange(0, len(paths))
        self.progress.setValue(0)
        bridge = Bridge()
        bridge.progress.connect(self._on_progress)
        bridge.done.connect(lambda _: self.progress.setVisible(False))
        self._bridge = bridge

        def work():
            from beviq.ai.models import class_names, load_yolo
            model = load_yolo(model_path)
            names = class_names(model)
            for i, path in enumerate(paths, 1):
                try:
                    img = read_image(path)
                    if img is None:
                        raise ValueError("cannot read image")
                    res = model.predict(img, conf=conf, verbose=False)[0]
                    dets = []
                    for box in res.boxes or []:
                        cid = int(box.cls[0])
                        dets.append({"class_id": cid, "class": str(names.get(cid, cid)),
                                     "confidence": float(box.conf[0]),
                                     "box": [float(v) for v in box.xyxy[0].tolist()],
                                     "size": (img.shape[1], img.shape[0])})
                    dets.sort(key=lambda d: -d["confidence"])
                    self.results[path] = dets
                except Exception as exc:
                    self.results[path] = []
                    self.errors[path] = str(exc)
                bridge.progress.emit(i, len(paths), path)
            bridge.done.emit(None)
        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, current, total, path):
        self.progress.setValue(current)
        self.order.append(path)
        dets = self.results.get(path, [])
        label = (f"{Path(path).name}  —  " + (f"ERROR" if path in self.errors else
                 (f"{dets[0]['class']} {dets[0]['confidence']:.2f}" + (f" (+{len(dets) - 1})" if len(dets) > 1 else "")
                  if dets else "no detection")))
        QListWidgetItem(label, self.list)
        if self.list.currentRow() < 0:
            self.list.setCurrentRow(0)

    def _render(self, path):
        img = read_image(path)
        if img is None:
            return None
        thick = max(2, img.shape[1] // 300)
        for d in self.results.get(path, []):
            x1, y1, x2, y2 = (int(v) for v in d["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), thick)
            text = f"{d['class']} {d['confidence']:.2f}"
            scale = max(0.5, img.shape[1] / 1400)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 200, 0), -1)
            cv2.putText(img, text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
        return img

    def _show(self, index):
        if index < 0 or index >= len(self.order):
            return
        path = self.order[index]
        self.current = path
        img = self._render(path)
        if img is not None:
            self.view.setPixmap(_pixmap(img).scaled(self.view.width(), self.view.height(),
                                                    Qt.KeepAspectRatio, Qt.SmoothTransformation))
        dets = self.results.get(path, [])
        fill_table(self.table, [[i + 1, d["class_id"], d["class"], f"{d['confidence']:.3f}",
                                 *[int(v) for v in d["box"]]] for i, d in enumerate(dets)])
        if path in self.errors:
            self.top.setText(f"<b>Error:</b> {self.errors[path]}")
        elif dets:
            self.top.setText(f"<b>{Path(path).name}</b><br>Top prediction: <b>{dets[0]['class']}</b> "
                             f"(class {dets[0]['class_id']}, confidence {dets[0]['confidence']:.1%})<br>"
                             f"{len(dets)} detection(s) at confidence ≥ {self.conf.value():.2f}")
        else:
            self.top.setText(f"<b>{Path(path).name}</b><br>No detection at confidence ≥ {self.conf.value():.2f}. "
                             "Lower the confidence and Re-run to see weaker predictions.")

    # ------------------------------------------------------------ output
    def _save_image(self):
        if not self.current:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save annotated image",
                                              f"{Path(self.current).stem}_detected.jpg", "Images (*.jpg *.png)")
        if path:
            write_image(path, self._render(self.current))

    def _export_csv(self):
        if not self.order:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export results", "detections.csv", "CSV (*.csv)")
        if not path:
            return
        model = Path(self.model_path.text()).name
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Model", "Image", "Folder", "Class_ID", "Predicted", "Confidence", "X1", "Y1", "X2", "Y2", "Error"])
            for p in self.order:
                dets = self.results.get(p, [])
                if not dets:
                    writer.writerow([model, Path(p).name, Path(p).parent.name, "", "NO DETECTION", "", "", "", "", "",
                                     self.errors.get(p, "")])
                for d in dets:
                    writer.writerow([model, Path(p).name, Path(p).parent.name, d["class_id"], d["class"],
                                     f"{d['confidence']:.4f}", *[int(v) for v in d["box"]], ""])
        QMessageBox.information(self, "Export", f"Saved {path}")

    def _save_labels(self):
        if not self.order:
            return
        folder = QFileDialog.getExistingDirectory(self, "Folder for YOLO label files (not your dataset folder)")
        if not folder:
            return
        count = 0
        for p in self.order:
            lines = []
            for d in self.results.get(p, []):
                w, h = d["size"]
                x1, y1, x2, y2 = d["box"]
                lines.append(f"{d['class_id']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            target = Path(folder) / f"{Path(p).stem}.txt"
            if target.exists():
                continue          # never overwrite existing label files
            target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            count += 1
        QMessageBox.information(self, "YOLO labels", f"Wrote {count} label file(s) to {folder} "
                                "(existing files were not overwritten).")
