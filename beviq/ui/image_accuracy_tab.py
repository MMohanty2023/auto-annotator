"""Check Accuracy tab: how often the model gets the brand and the box right."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                             QProgressBar, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from beviq import image_accuracy as ia
from beviq.core.image_io import IMAGE_EXTENSIONS, read_image
from beviq.core.settings import load_settings
from .common import Bridge, button, fill_table, make_table, row, selected_keys
from .quick_tools import _default_model, _pixmap, _remember
from .ux import CSS, Collapsible, MetricCard, StepCard, Verdict, big_button, card_grid, tone_for

STATUS_HELP = {
    "Correct": "right brand (and right box, if labels exist)",
    "Partially correct": "some boxes right, some wrong or missing",
    "Brand correct, location wrong": "right name, box in the wrong place",
    "Wrong brand (object found)": "box in the right place, wrong name",
    "Wrong brand": "wrong name",
    "Missed (no detection)": "model found nothing",
    "False detection (brand not in model)": "model doesn't know this brand but named one",
    "Correct rejection (brand not in model)": "model doesn't know this brand and correctly found nothing",
    "No ground truth": "true brand unknown",
}


class ImageAccuracyWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(CSS)
        self.report = None
        self._stop = False
        lay = QVBoxLayout(self)
        title = QLabel("🎯 Check Accuracy")
        title.setObjectName("sectionTitle")
        sub = QLabel("Find out how often the model names the right brand and draws the box in the right place.")
        sub.setObjectName("muted")
        lay.addWidget(title)
        lay.addWidget(sub)

        steps = QHBoxLayout()
        self.step1 = StepCard(1, "Choose the model", "The .pt file you want to test.")
        self.model_path = QLineEdit(_default_model("detect_model"))
        self.model_path.textChanged.connect(self._model_hint)
        self.step1.add(row(self.model_path, button("Browse", self._browse_model)))
        self.step2 = StepCard(2, "Choose the test images",
                              "A folder with brand sub-folders (e.g. Heineken\\…) or files named Brand__x.jpg.")
        self.folder = QLineEdit(load_settings().get("image_accuracy_folder", ""))
        self.folder.textChanged.connect(self._folder_hint)
        self.step2.add(row(self.folder, button("Browse", self._browse_folder)))
        self.step3 = StepCard(3, "Check", "The model runs on every image and each answer is compared with the "
                                          "correct brand (and box, when a label file exists).")
        self.start_btn = big_button("▶  Check accuracy", self.start)
        self.stop_btn = button("Stop", self.stop)
        self.stop_btn.setEnabled(False)
        self.step3.add(row(self.start_btn, self.stop_btn, None))
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.step3.add(self.progress)
        advanced = Collapsible("Advanced settings")
        self.source = QComboBox()
        for key, label in (("auto", "Automatic"), ("folder", "Brand folder name"),
                           ("filename", "File name (Brand__x.jpg)"), ("label", "Label class (classes.txt)")):
            self.source.addItem(label, key)
        self.iou = QDoubleSpinBox()
        self.iou.setRange(0.1, 0.95)
        self.iou.setSingleStep(0.05)
        self.iou.setValue(0.5)
        self.iou.setToolTip("How much a box must overlap the correct box to count as right (0.5 = half)")
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        self.conf.setToolTip("Predictions less sure than this are ignored")
        self.limit = QSpinBox()
        self.limit.setRange(0, 100000)
        self.limit.setSpecialValueText("all images")
        self.limit.setToolTip("Test on a sample (e.g. 100) for a quick result")
        self.labels = QLineEdit()
        self.labels.setPlaceholderText("Separate labels folder (optional)")
        self.classes = QLineEdit()
        self.classes.setPlaceholderText("classes.txt (optional)")
        advanced.add(row("Correct brand from:", self.source, "Images to test:", self.limit))
        advanced.add(row("Box overlap needed (IoU):", self.iou, "Minimum confidence:", self.conf))
        advanced.add(row(self.labels, button("…", lambda: self._browse_dir(self.labels)), self.classes,
                         button("…", self._browse_classes)))
        self.step3.add(advanced)
        for s in (self.step1, self.step2, self.step3):
            steps.addWidget(s, 1)
        lay.addLayout(steps)

        self.verdict = Verdict("Choose a model and a folder, then click <b>Check accuracy</b>.")
        lay.addWidget(self.verdict)

        self.cards = {
            "recognition": MetricCard("Right brand", "Of the images of brands the model knows, how many it named correctly."),
            "correct": MetricCard("Correct answers", "Images where the model named the right brand."),
            "wrong": MetricCard("Wrong brand", "Images where the model named a different brand."),
            "missed": MetricCard("Missed", "The brand is in the image but the model found nothing."),
            "f1": MetricCard("Box accuracy (F1)", "Overall box score: right boxes vs wrong/missing ones."),
            "precision": MetricCard("Precision", "Of all boxes the model drew, how many were right."),
            "recall": MetricCard("Recall", "Of all correct boxes, how many the model found."),
            "iou": MetricCard("Box overlap (IoU)", "How well right boxes cover the correct box (1.0 = perfect)."),
            "brand_id": MetricCard("Right Brand ID", "Model's class ID equals the brand's ID."),
            "location": MetricCard("Right brand, wrong box", "Name correct but the box is in the wrong place."),
            "false": MetricCard("False alarms", "Brands the model doesn't know, but it still named one."),
            "confidence": MetricCard("Average confidence", "How sure the model was (correct / wrong answers)."),
        }
        lay.addWidget(card_grid(list(self.cards.values()), columns=6))

        tabs = QTabWidget()
        per_image = QWidget()
        pi = QVBoxLayout(per_image)
        self.status_filter = QComboBox()
        self.status_filter.addItem("All images", None)
        for s in ia.STATUSES:
            self.status_filter.addItem(f"{s} — {STATUS_HELP[s]}", s)
        self.status_filter.currentIndexChanged.connect(self._fill_images)
        pi.addWidget(row("Show:", self.status_filter, button("Export CSV…", self.export), None))
        split = QSplitter()
        self.image_table = make_table(["Image", "Correct brand", "Model said", "Sure", "Result", "Box overlap"])
        self.image_table.itemSelectionChanged.connect(self._preview)
        split.addWidget(self.image_table)
        right = QWidget()
        rl = QVBoxLayout(right)
        self.preview_label = QLabel("Click an image in the list to see it here")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(420, 320)
        self.preview_info = QLabel()
        self.preview_info.setWordWrap(True)
        self.preview_info.setTextFormat(Qt.RichText)
        legend = QLabel("<span style='color:#1e78eb'>■</span> correct box (label) &nbsp; "
                        "<span style='color:#16a34a'>■</span> model right &nbsp; "
                        "<span style='color:#dc2626'>■</span> model wrong")
        legend.setTextFormat(Qt.RichText)
        rl.addWidget(self.preview_label, 1)
        rl.addWidget(self.preview_info)
        rl.addWidget(legend)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        pi.addWidget(split, 1)
        self.brand_table = make_table(["Brand", "Model knows it?", "Images", "Named correctly", "Accuracy",
                                       "Missed", "Most often confused with"])
        tabs.addTab(per_image, "Every image")
        tabs.addTab(self.brand_table, "Every brand")
        lay.addWidget(tabs, 1)
        self._model_hint()
        self._folder_hint()

    # ------------------------------------------------------------- hints
    def _model_hint(self):
        path = self.model_path.text().strip()
        if not path or not Path(path).is_file():
            self.step1.set_hint("❗ Select a model file (.pt).")
            return
        try:
            from beviq.ai.models import class_names, load_yolo
            n = len(class_names(load_yolo(path)))
            self.step1.set_hint(f"✅ {Path(path).name} · knows {n} brands")
        except Exception as exc:
            self.step1.set_hint(f"❗ Cannot open the model: {exc}")

    def _folder_hint(self):
        folder = Path(self.folder.text().strip())
        if not self.folder.text().strip() or not folder.is_dir():
            self.step2.set_hint("A folder with brand sub-folders (e.g. Heineken\\…) or files named Brand__x.jpg.")
            return
        images = [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        labels = sum(1 for p in images if p.with_suffix(".txt").is_file())
        box_note = (f"{labels} have label files → box accuracy will be checked." if labels else
                    "No label files → only the brand name is checked (box accuracy needs .txt labels).")
        self.step2.set_hint(f"✅ {len(images)} images found. {box_note}")

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Model", "", "YOLO model (*.pt)")
        if path:
            self.model_path.setText(os.path.normpath(path))
            _remember("detect_model", self.model_path.text())

    def _browse_folder(self):
        self._browse_dir(self.folder)
        _remember("image_accuracy_folder", self.folder.text())

    def _browse_classes(self):
        path, _ = QFileDialog.getOpenFileName(self, "classes.txt", "", "Text (*.txt)")
        if path:
            self.classes.setText(os.path.normpath(path))

    def _browse_dir(self, line):
        folder = QFileDialog.getExistingDirectory(self, "Select folder")
        if folder:
            line.setText(os.path.normpath(folder))

    # --------------------------------------------------------------- run
    def start(self):
        model, folder = self.model_path.text().strip(), self.folder.text().strip()
        if not Path(model).is_file() or not Path(folder).is_dir():
            QMessageBox.warning(self, "Check accuracy", "Step 1: choose a model file. Step 2: choose an image folder.")
            return
        _remember("image_accuracy_folder", folder)
        options = ia.Options(iou_threshold=self.iou.value(), confidence=self.conf.value(),
                             brand_source=self.source.currentData(), labels_dir=self.labels.text().strip(),
                             classes_file=self.classes.text().strip())
        images = ia.list_images(folder)
        if self.limit.value():
            images = images[::max(1, len(images) // self.limit.value())][:self.limit.value()]
        if not images:
            QMessageBox.information(self, "Check accuracy", "No images found in that folder.")
            return
        self._stop = False
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(images))
        self.verdict.show_text(f"Checking {len(images)} images…", "info")
        bridge = Bridge()
        bridge.progress.connect(lambda c, t, m: (self.progress.setValue(c),
                                                 self.progress.setFormat(f"{c} / {t} images")))
        bridge.done.connect(self._done)
        bridge.failed.connect(self._failed)
        self._bridge = bridge

        def work():
            try:
                bridge.done.emit(ia.run(model, folder, options, bridge.progress.emit, lambda: self._stop, images))
            except Exception as exc:
                bridge.failed.emit(str(exc))
        threading.Thread(target=work, daemon=True).start()

    def stop(self):
        self._stop = True

    def _failed(self, message):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setVisible(False)
        self.verdict.show_text(f"❌ The check failed: {message}", "bad")

    # ------------------------------------------------------------ results
    def _done(self, r):
        self.report = r
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress.setVisible(False)
        known, unknown = r["trained_images"], r["untrained_images"]
        right_known = round(r["recognition_accuracy"] * known)
        false_alarms = r["false_detections_untrained"]
        lines = []
        if known:
            acc = r["recognition_accuracy"]
            icon = {"good": "✅", "ok": "⚠️", "bad": "❌"}[tone_for(acc)]
            lines.append(f"{icon} <b>The model named the right brand on {right_known} of {known} images "
                         f"({acc:.0%})</b> of brands it knows.")
            tone = tone_for(acc)
        else:
            lines.append("⚠️ <b>None of these images are of brands the model knows</b>, so it cannot name them correctly.")
            tone = "ok"
        if unknown:
            lines.append(f"On {unknown} image(s) of brands it doesn't know, it correctly found nothing on "
                         f"{unknown - false_alarms} and named a wrong brand on {false_alarms}.")
        if r["with_boxes"] and r["f1"] is not None:
            lines.append(f"Boxes: F1 {r['f1']:.0%} (precision {r['detection_precision']:.0%}, recall "
                         f"{r['detection_recall']:.0%}), average overlap {r['mean_iou'] or 0:.2f}.")
        else:
            lines.append("ℹ️ Box accuracy was not checked: no label (.txt) files were found next to the images.")
        if known and r["recognition_accuracy"] == 1.0:
            lines.append("<i>100%: if these images were also used for training, test on new photos for a true score.</i>")
        self.verdict.show_text("<br>".join(lines), tone)

        def pct(v):
            return "–" if v is None else f"{v:.0%}"
        c = self.cards
        c["recognition"].set(pct(r["recognition_accuracy"]) if known else "–", tone_for(r["recognition_accuracy"]) if known else "none")
        c["correct"].set(str(r["correct_predictions"]), "good" if r["correct_predictions"] else "none")
        c["wrong"].set(str(r["incorrect_predictions"]), "good" if not r["incorrect_predictions"] else "bad")
        c["missed"].set(str(r["missed_detections"]), "good" if not r["missed_detections"] else "ok")
        needs = "Needs label files" if r["f1"] is None else None
        c["f1"].set(pct(r["f1"]), tone_for(r["f1"]), needs or "Overall box score: right boxes vs wrong/missing ones.")
        c["precision"].set(pct(r["detection_precision"]), tone_for(r["detection_precision"]),
                           needs or "Of all boxes the model drew, how many were right.")
        c["recall"].set(pct(r["detection_recall"]), tone_for(r["detection_recall"]),
                        needs or "Of all correct boxes, how many the model found.")
        c["iou"].set("–" if r["mean_iou"] is None else f"{r['mean_iou']:.2f}", tone_for(r["mean_iou"], 0.75, 0.5),
                     needs or "How well right boxes cover the correct box (1.0 = perfect).")
        c["brand_id"].set(pct(r["brand_id_accuracy"]) if known else "–", tone_for(r["brand_id_accuracy"]) if known else "none")
        c["location"].set(str(r["brand_correct_location_wrong"]) if r["with_boxes"] else "–",
                          ("good" if not r["brand_correct_location_wrong"] else "bad") if r["with_boxes"] else "none")
        c["false"].set(str(false_alarms), "good" if not false_alarms else "bad")
        cc, cw = r["average_confidence_correct"], r["average_confidence_wrong"]
        c["confidence"].set(f"{r['average_confidence']:.2f}", "none",
                            f"Correct answers {'–' if cc is None else f'{cc:.2f}'} · wrong answers "
                            f"{'–' if cw is None else f'{cw:.2f}'} (1.00 = completely sure)")
        self._fill_images()
        fill_table(self.brand_table, [[b["brand"], "" if b["in_model"] is None else ("Yes" if b["in_model"] else "No"),
                                       b["images"], b["recognised"], f"{b['recognition_accuracy']:.0%}", b["missed"],
                                       b["most_confused_with"]] for b in r["per_brand"]])

    def _fill_images(self):
        if not self.report:
            return
        wanted = self.status_filter.currentData()
        rows, keys = [], []
        for index, r in enumerate(self.report["results"]):
            if wanted and r["status"] != wanted:
                continue
            top = r.get("top") or {}
            rows.append([Path(r["image"]).name, r.get("true_brand", ""), top.get("class", "nothing found"),
                         f"{top['confidence']:.0%}" if top else "", r["status"],
                         f"{r.get('best_iou_any_class', 0):.2f}" if r.get("has_boxes") else "–"])
            keys.append(index)
        fill_table(self.image_table, rows, keys)

    def _preview(self):
        keys = selected_keys(self.image_table)
        if not keys or not self.report:
            return
        r = self.report["results"][keys[0]]
        img = read_image(r["image"])
        if img is None:
            return
        t = max(2, img.shape[1] // 250)
        for g in r.get("truth", {}).get("boxes", []):
            x1, y1, x2, y2 = (int(v) for v in g["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (235, 120, 30), t)
        tp_boxes = {tuple(p["box"]) for p in r.get("tp", [])}
        for i, p in enumerate(r.get("preds", [])):
            ok = tuple(p["box"]) in tp_boxes or (not r.get("has_boxes") and i == 0 and r.get("recognition_correct"))
            color = (40, 170, 40) if ok else (40, 40, 220)
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
            cv2.putText(img, f"{p['class']} {p['confidence']:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.5, img.shape[1] / 1200), color, t, cv2.LINE_AA)
        self.preview_label.setPixmap(_pixmap(img).scaled(self.preview_label.width(), self.preview_label.height(),
                                                         Qt.KeepAspectRatio, Qt.SmoothTransformation))
        top = r.get("top")
        said = f"<b>{top['class']}</b> ({top['confidence']:.0%} sure)" if top else "<b>nothing</b>"
        self.preview_info.setText(f"<b>{Path(r['image']).name}</b><br>Correct brand: <b>{r.get('true_brand') or '?'}</b>"
                                  f" · Model said: {said}<br>Result: <b>{r['status']}</b> — "
                                  f"{STATUS_HELP.get(r['status'], '')}")

    def export(self):
        if not self.report:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export results", "accuracy_results.csv", "CSV (*.csv)")
        if path:
            ia.export_csv(self.report, path)
            QMessageBox.information(self, "Export", f"Saved {path}")
