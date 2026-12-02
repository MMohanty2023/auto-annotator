"""'Test an Image' and 'Check Old CSV' tabs for the Grid Tool (annotation_core.py)."""

from __future__ import annotations

import csv
import os
import threading
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QListWidgetItem, QMessageBox, QProgressBar, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from beviq.core.image_io import IMAGE_EXTENSIONS, read_image, write_image
from beviq.core.settings import PROJECT_ROOT, load_settings, save_settings
from beviq.prediction_accuracy import evaluate_csv, write_report
from .common import Bridge, button, fill_table, make_table, row
from .ux import CSS, Collapsible, MetricCard, StepCard, Verdict, big_button, card_grid, tone_for

KNOWN_BEST = Path(r"C:\Users\ANUVAB MOHANTY\Downloads\New folder\New folder\best.pt")


def _default_model(key: str) -> str:
    saved = load_settings().get(key)
    if saved and Path(saved).is_file():
        return saved
    for candidate in (KNOWN_BEST, PROJECT_ROOT / "models" / "yolo11n.pt"):
        if candidate.is_file():
            return str(candidate)
    return ""


def _remember(key: str, value) -> None:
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


def _model_summary(path: str) -> str:
    if not path or not Path(path).is_file():
        return "❗ Select a model file (.pt)."
    try:
        from beviq.ai.models import class_names, load_yolo
        return f"✅ {Path(path).name} · knows {len(class_names(load_yolo(path)))} brands"
    except Exception as exc:
        return f"❗ Cannot open the model: {exc}"


# ============================================================ check old CSV
class AccuracyWidget(QWidget):
    """Accuracy of an existing prediction CSV (no model run needed)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(CSS)
        self.report = None
        lay = QVBoxLayout(self)
        title = QLabel("📄 Check Old CSV")
        title.setObjectName("sectionTitle")
        sub = QLabel("Already have a results file such as all_model_predictions.csv? Calculate its real accuracy "
                     "here, without running the model again.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(title)
        lay.addWidget(sub)
        steps = QHBoxLayout()
        s1 = StepCard(1, "Choose the results CSV", "The file with Image, Folder and Predicted columns.")
        self.csv_path = QLineEdit(load_settings().get("accuracy_csv", ""))
        s1.add(row(self.csv_path, button("Browse", lambda: _browse_file(
            self, self.csv_path, "Results CSV", "CSV (*.csv)", "accuracy_csv"))))
        self.s2 = StepCard(2, "Choose the model (optional)",
                           "Lets the check separate brands the model was trained on from brands it never saw.")
        self.model_path = QLineEdit(_default_model("accuracy_model"))
        self.model_path.textChanged.connect(lambda: self.s2.set_hint(_model_summary(self.model_path.text().strip())))
        self.s2.add(row(self.model_path, button("Browse", lambda: _browse_file(
            self, self.model_path, "Model", "YOLO model (*.pt)", "accuracy_model"))))
        s3 = StepCard(3, "Calculate", "The correct brand is read from each image's brand folder when the CSV's "
                                      "'true' column is not usable.")
        s3.add(row(big_button("▶  Calculate accuracy", self.calculate), None))
        for s in (s1, self.s2, s3):
            steps.addWidget(s, 1)
        lay.addLayout(steps)
        self.s2.set_hint(_model_summary(self.model_path.text().strip()))
        self.verdict = Verdict("Choose the CSV and click <b>Calculate accuracy</b>.")
        lay.addWidget(self.verdict)
        self.cards = {
            "known_acc": MetricCard("Accuracy on known brands", "Brands the model was trained on: named correctly."),
            "all_acc": MetricCard("Accuracy on all images", "Includes brands the model has never seen."),
            "correct": MetricCard("Correct", "Images with the right brand."),
            "wrong": MetricCard("Wrong brand", "Images where the model named a different brand."),
            "none": MetricCard("Nothing found", "Images where the model detected nothing."),
            "false": MetricCard("False alarms", "Unknown brands where the model still named one."),
        }
        lay.addWidget(card_grid(list(self.cards.values()), columns=6))
        tabs = QTabWidget()
        brand_box = QWidget()
        bl = QVBoxLayout(brand_box)
        self.brand_filter = QComboBox()
        self.brand_filter.addItems(["All brands", "Brands the model knows", "Brands the model doesn't know",
                                    "Not 100% correct", "Has wrong predictions"])
        self.brand_filter.currentIndexChanged.connect(self._fill)
        bl.addWidget(row("Show:", self.brand_filter, button("Export CSV…", self.export), None))
        self.brand_table = make_table(["Brand", "Model knows it?", "Images", "Something found", "Correct",
                                       "Accuracy", "Most often confused with"])
        bl.addWidget(self.brand_table)
        self.image_table = make_table(["Image", "Correct brand", "Model said", "Sure", "Result"])
        tabs.addTab(brand_box, "Every brand")
        tabs.addTab(self.image_table, "Every image")
        lay.addWidget(tabs, 1)

    def calculate(self):
        path = self.csv_path.text().strip()
        if not Path(path).is_file():
            QMessageBox.warning(self, "Check Old CSV", "Step 1: choose the results CSV.")
            return
        _remember("accuracy_csv", path)
        classes = None
        model = self.model_path.text().strip()
        if model and Path(model).is_file():
            try:
                from beviq.ai.models import class_names, load_yolo
                classes = list(class_names(load_yolo(model)).values())
            except Exception as exc:
                QMessageBox.warning(self, "Check Old CSV", f"Could not read the model's brands: {exc}")
        try:
            self.report = evaluate_csv(path, classes)
        except Exception as exc:
            self.verdict.show_text(f"❌ {exc}", "bad")
            return
        r = self.report
        o = r["overall"]
        lines = []
        tone = tone_for(o["accuracy"])
        if "trained_brands" in r:
            k, u = r["trained_brands"], r["untrained_brands"]
            tone = tone_for(k["accuracy"]) if k["images"] else "ok"
            icon = {"good": "✅", "ok": "⚠️", "bad": "❌"}.get(tone, "ℹ️")
            lines.append(f"{icon} <b>On the {r['trained_brand_count']} brands the model was trained on: "
                         f"{k['correct']} of {k['images']} images correct ({k['accuracy']:.0%}).</b>")
            lines.append(f"The other {r['untrained_brand_count']} brands are not in the model: it correctly found "
                         f"nothing on {u['no_detection']} of {u['images']} images and named a wrong brand on "
                         f"{u['wrong_brand']}.")
            lines.append(f"Over all {o['images']} images the accuracy is {o['accuracy']:.0%}, low mainly because "
                         "most brands were never trained." if o["accuracy"] < 0.7 and k["accuracy"] > 0.9 else
                         f"Over all {o['images']} images the accuracy is {o['accuracy']:.0%}.")
            if k["accuracy"] == 1.0:
                lines.append("<i>100%: if these images were also used for training, test on new photos.</i>")
        else:
            lines.append(f"<b>{o['correct']} of {o['images']} images correct ({o['accuracy']:.0%}).</b> "
                         "Add the model in step 2 to see accuracy on the brands it was trained on.")
        lines.append(f"<span style='color:#64748b'>Correct brand taken from: {r['ground_truth_source']}.</span>")
        self.verdict.show_text("<br>".join(lines), tone)
        c = self.cards
        if "trained_brands" in r:
            k, u = r["trained_brands"], r["untrained_brands"]
            c["known_acc"].set(f"{k['accuracy']:.0%}", tone_for(k["accuracy"]))
            c["false"].set(str(u["wrong_brand"]), "good" if not u["wrong_brand"] else "bad")
        else:
            c["known_acc"].set("–", "none", "Choose the model in step 2 to see this.")
            c["false"].set("–", "none", "Choose the model in step 2 to see this.")
        c["all_acc"].set(f"{o['accuracy']:.0%}", tone_for(o["accuracy"]))
        c["correct"].set(str(o["correct"]), "good" if o["correct"] else "none")
        c["wrong"].set(str(o["wrong_brand"]), "good" if not o["wrong_brand"] else "bad")
        c["none"].set(str(o["no_detection"]), "none")
        self._fill()
        fill_table(self.image_table, [[i["image"], i["truth"], i["prediction"] if i["detected"] else "nothing found",
                                       f"{i['confidence']:.0%}" if i["detected"] else "",
                                       "Correct" if i["correct"] else ("Wrong brand" if i["detected"] else "Nothing found")]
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
                         b["images"], b["detected"], b["correct"], f"{b['accuracy']:.0%}", b["most_confused_with"]])
        fill_table(self.brand_table, rows)

    def export(self):
        if not self.report:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save per-brand report", "accuracy_per_brand.csv", "CSV (*.csv)")
        if path:
            write_report(self.report, path)
            QMessageBox.information(self, "Export", f"Saved {path}")


# ============================================================ test an image
class DetectionWidget(QWidget):
    """Roboflow-style 'try the model': drop images, see every detection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(CSS)
        self.setAcceptDrops(True)
        self.results: dict[str, list[dict]] = {}
        self.errors: dict[str, str] = {}
        self.order: list[str] = []
        self.current = None
        lay = QVBoxLayout(self)
        title = QLabel("🔍 Test an Image")
        title.setObjectName("sectionTitle")
        sub = QLabel("Drop a photo (or a whole folder) to see what the model detects: brand name, how sure it is, "
                     "and where the box is. Your images are never changed.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(title)
        lay.addWidget(sub)
        steps = QHBoxLayout()
        self.s1 = StepCard(1, "Model", "")
        self.model_path = QLineEdit(_default_model("detect_model"))
        self.model_path.textChanged.connect(lambda: self.s1.set_hint(_model_summary(self.model_path.text().strip())))
        self.s1.add(row(self.model_path, button("Browse", lambda: _browse_file(
            self, self.model_path, "Model", "YOLO model (*.pt *.onnx)", "detect_model"))))
        s2 = StepCard(2, "Add images", "Drag & drop onto this window, or:")
        s2.add(row(big_button("📂  Open images", self._open_images), button("🗂 Open folder", self._open_folder),
                   button("Clear", self._clear), None))
        advanced = Collapsible("Settings")
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(float(load_settings().get("detect_conf", 0.25)))
        self.conf.setToolTip("Predictions less sure than this are hidden")
        advanced.add(row("Minimum confidence:", self.conf, button("↻ Run again", self._rerun), None))
        s2.add(advanced)
        steps.addWidget(self.s1, 1)
        steps.addWidget(s2, 1)
        lay.addLayout(steps)
        self.s1.set_hint(_model_summary(self.model_path.text().strip()))
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        lay.addWidget(self.progress)

        split = QSplitter()
        self.list = QListWidget()
        self.list.setMinimumWidth(240)
        self.list.currentRowChanged.connect(self._show)
        split.addWidget(self.list)
        self.view = QLabel("⬇  Drop images here\n\nor click “Open images”")
        self.view.setObjectName("dropZone")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setMinimumSize(500, 380)
        split.addWidget(self.view)
        side = QWidget()
        sl = QVBoxLayout(side)
        self.top_card = MetricCard("Top prediction", "The brand the model is most sure about.")
        self.count_card = MetricCard("Detections", "Boxes found in this image.")
        sl.addWidget(self.top_card)
        sl.addWidget(self.count_card)
        self.table = make_table(["#", "Brand", "Brand ID", "Sure", "Box (x1, y1, x2, y2)"])
        sl.addWidget(QLabel("All detections in this image:"))
        sl.addWidget(self.table, 1)
        sl.addWidget(row(button("💾 Save image with boxes", self._save_image), None))
        sl.addWidget(row(button("Export all results (CSV)", self._export_csv),
                         button("Save YOLO labels…", self._save_labels)))
        split.addWidget(side)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 4)
        split.setStretchFactor(2, 2)
        lay.addWidget(split, 1)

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
        self._clear()
        if paths:
            self._run(paths)

    def _clear(self):
        self.results.clear()
        self.errors.clear()
        self.order.clear()
        self.list.clear()
        self.table.setRowCount(0)
        self.view.setPixmap(QPixmap())
        self.view.setText("⬇  Drop images here\n\nor click “Open images”")
        self.top_card.set("–", "none")
        self.count_card.set("–", "none")

    # ------------------------------------------------------------ detect
    def _run(self, paths):
        model_path = self.model_path.text().strip()
        if not Path(model_path).is_file():
            QMessageBox.warning(self, "Test an Image", "Step 1: choose a model file first.")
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
                    dets = [{"class_id": int(b.cls[0]), "class": str(names.get(int(b.cls[0]), b.cls[0])),
                             "confidence": float(b.conf[0]), "box": [float(v) for v in b.xyxy[0].tolist()],
                             "size": (img.shape[1], img.shape[0])} for b in (res.boxes or [])]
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
        self.progress.setFormat(f"{current} / {total} images")
        self.order.append(path)
        dets = self.results.get(path, [])
        mark = "⚠" if path in self.errors else ("✅" if dets else "○")
        label = f"{mark} {Path(path).name}\n    " + ("error" if path in self.errors else
                                                   (f"{dets[0]['class']} · {dets[0]['confidence']:.0%}" if dets
                                                    else "nothing found"))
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
            cv2.rectangle(img, (x1, y1), (x2, y2), (229, 70, 79), thick)
            text = f"{d['class']} {d['confidence']:.0%}"
            scale = max(0.5, img.shape[1] / 1400)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            lx = max(0, min(x1, img.shape[1] - tw - 6))          # keep the label inside the image
            ly = y1 if y1 - th - 8 >= 0 else min(img.shape[0] - 2, y2 + th + 8)
            cv2.rectangle(img, (lx, ly - th - 8), (lx + tw + 6, ly), (229, 70, 79), -1)
            cv2.putText(img, text, (lx + 3, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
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
        fill_table(self.table, [[i + 1, d["class"], d["class_id"], f"{d['confidence']:.0%}",
                                 ", ".join(str(int(v)) for v in d["box"])] for i, d in enumerate(dets)])
        if path in self.errors:
            self.top_card.set("Error", "bad", self.errors[path])
            self.count_card.set("0", "none")
        elif dets:
            top = dets[0]
            self.top_card.set(top["class"], tone_for(top["confidence"], 0.8, 0.5),
                              f"{top['confidence']:.0%} sure · Brand ID {top['class_id']}")
            self.count_card.set(str(len(dets)), "none", f"Boxes at confidence ≥ {self.conf.value():.0%}")
        else:
            self.top_card.set("Nothing found", "ok", "Lower the minimum confidence in Settings and run again "
                                                     "to see weaker guesses.")
            self.count_card.set("0", "none")

    # ------------------------------------------------------------ output
    def _save_image(self):
        if not self.current:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save image with boxes",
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
