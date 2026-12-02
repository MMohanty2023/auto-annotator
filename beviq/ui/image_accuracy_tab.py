"""Image Accuracy tab: recognition + detection accuracy of a model on labelled images."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QLabel, QLineEdit, QMessageBox, QProgressBar,
                             QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from beviq import image_accuracy as ia
from beviq.core.image_io import read_image
from beviq.core.settings import load_settings
from .common import Bridge, button, fill_table, make_table, row, selected_keys
from .quick_tools import _browse_file, _default_model, _pixmap, _remember


class ImageAccuracyWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.report = None
        self._stop = False
        lay = QVBoxLayout(self)
        heading = QLabel("Image Accuracy")
        heading.setObjectName("sectionTitle")
        lay.addWidget(heading)
        note = QLabel("Runs the model on your images and compares with ground truth: the true brand (brand folder, "
                      "file-name prefix 'Brand__x.jpg', or label class via classes.txt) and the true boxes (YOLO .txt "
                      "labels next to the images). Images without labels get brand-recognition results only.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        self.model_path = QLineEdit(_default_model("detect_model"))
        self.folder = QLineEdit(load_settings().get("image_accuracy_folder", ""))
        self.folder.setPlaceholderText("Image folder (brand sub-folders or Brand__file.jpg names)")
        self.labels = QLineEdit()
        self.labels.setPlaceholderText("Optional: separate labels folder")
        self.classes = QLineEdit()
        self.classes.setPlaceholderText("Optional: classes.txt for label class IDs")
        self.source = QComboBox()
        for key, label in (("auto", "Auto (label > file name > folder)"), ("folder", "Brand folder"),
                           ("filename", "File-name prefix (Brand__x.jpg)"), ("label", "Label class (classes.txt)")):
            self.source.addItem(label, key)
        self.iou = QDoubleSpinBox()
        self.iou.setRange(0.1, 0.95)
        self.iou.setSingleStep(0.05)
        self.iou.setValue(0.5)
        self.conf = QDoubleSpinBox()
        self.conf.setRange(0.01, 0.99)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        self.limit = QSpinBox()
        self.limit.setRange(0, 100000)
        self.limit.setSpecialValueText("all")
        lay.addWidget(row("Model:", self.model_path,
                          button("Browse", lambda: _browse_file(self, self.model_path, "Model", "YOLO model (*.pt)",
                                                                "detect_model")),
                          "Images:", self.folder, button("Browse", self._browse_folder)))
        lay.addWidget(row("True brand from:", self.source, self.labels, button("…", lambda: self._browse_dir(self.labels)),
                          self.classes,
                          button("…", lambda: _browse_file(self, self.classes, "classes.txt", "Text (*.txt)"))))
        self.start_btn = button("▶ Check accuracy", self.start, "primary")
        lay.addWidget(row("IoU ≥", self.iou, "Confidence ≥", self.conf, "Images:", self.limit, self.start_btn,
                          button("⏹ Stop", self.stop), button("Export CSV…", self.export), None))
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        lay.addWidget(self.progress)
        self.summary = QLabel("Choose a model and an image folder, then click Check accuracy.")
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

        tabs = QTabWidget()
        per_image = QWidget()
        pi = QVBoxLayout(per_image)
        self.status_filter = QComboBox()
        self.status_filter.addItem("All statuses", None)
        for s in ia.STATUSES:
            self.status_filter.addItem(s, s)
        self.status_filter.currentIndexChanged.connect(self._fill_images)
        pi.addWidget(row("Show:", self.status_filter, None))
        split = QSplitter()
        self.image_table = make_table(["Image", "True brand", "ID", "Top prediction", "ID", "Conf", "Brand ok",
                                       "GT boxes", "TP", "FP", "Missed", "Best IoU", "Status"])
        self.image_table.itemSelectionChanged.connect(self._preview)
        split.addWidget(self.image_table)
        self.preview_label = QLabel("Select an image")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumWidth(420)
        split.addWidget(self.preview_label)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        pi.addWidget(split, 1)
        legend = QLabel("Preview: blue = ground truth · green = correct detection · red = wrong or extra detection")
        legend.setObjectName("muted")
        pi.addWidget(legend)
        self.brand_table = make_table(["Brand", "In model", "Images", "Recognised", "Recognition acc.", "TP", "FP",
                                       "Missed boxes", "No detection", "Most confused with"])
        tabs.addTab(per_image, "Per image")
        tabs.addTab(self.brand_table, "Per brand")
        lay.addWidget(tabs, 1)

    # ---------------------------------------------------------------- run
    def _browse_folder(self):
        self._browse_dir(self.folder)
        _remember("image_accuracy_folder", self.folder.text())

    def _browse_dir(self, line):
        folder = QFileDialog.getExistingDirectory(self, "Select folder")
        if folder:
            line.setText(os.path.normpath(folder))

    def start(self):
        model, folder = self.model_path.text().strip(), self.folder.text().strip()
        if not Path(model).is_file() or not Path(folder).is_dir():
            QMessageBox.warning(self, "Image Accuracy", "Select a model file and an image folder.")
            return
        _remember("image_accuracy_folder", folder)
        options = ia.Options(iou_threshold=self.iou.value(), confidence=self.conf.value(),
                             brand_source=self.source.currentData(), labels_dir=self.labels.text().strip(),
                             classes_file=self.classes.text().strip())
        images = ia.list_images(folder)
        if self.limit.value():
            images = images[::max(1, len(images) // self.limit.value())][:self.limit.value()]
        if not images:
            QMessageBox.information(self, "Image Accuracy", "No images found in that folder.")
            return
        self._stop = False
        self.start_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(images))
        bridge = Bridge()
        bridge.progress.connect(lambda c, t, m: (self.progress.setValue(c), self.summary.setText(f"{c} / {t}: {m}")))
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
        self.progress.setVisible(False)
        QMessageBox.critical(self, "Image Accuracy", message)

    # ------------------------------------------------------------ results
    def _done(self, report):
        self.report = report
        self.start_btn.setEnabled(True)
        self.progress.setVisible(False)
        r = report

        def pct(v):
            return "–" if v is None else f"{v:.1%}"
        conf_c = "–" if r["average_confidence_correct"] is None else f"{r['average_confidence_correct']:.2f}"
        conf_w = "–" if r["average_confidence_wrong"] is None else f"{r['average_confidence_wrong']:.2f}"
        box_note = ("" if r["with_boxes"] else "<br><i>No label files found: box metrics (precision, recall, F1, "
                    "IoU, missed boxes) need YOLO .txt ground-truth labels next to the images.</i>")
        self.summary.setText(
            f"<b>{r['images']}</b> images · {r['evaluated']} with a known brand · {r['with_boxes']} with ground-truth "
            f"boxes · {r['trained_images']} of brands the model knows, {r['untrained_images']} of brands it does not"
            "<table cellspacing=8><tr>"
            f"<td>Image recognition accuracy<br><b>{pct(r['recognition_accuracy'])}</b></td>"
            f"<td>Brand ID accuracy<br><b>{pct(r['brand_id_accuracy'])}</b></td>"
            f"<td>Detection accuracy<br><b>{pct(r['detection_accuracy'])}</b></td>"
            f"<td>Precision<br><b>{pct(r['detection_precision'])}</b></td>"
            f"<td>Recall<br><b>{pct(r['detection_recall'])}</b></td>"
            f"<td>F1<br><b>{pct(r['f1'])}</b></td>"
            f"<td>Mean IoU (matched)<br><b>{'–' if r['mean_iou'] is None else format(r['mean_iou'], '.3f')}</b></td></tr><tr>"
            f"<td>Correct predictions<br><b>{r['correct_predictions']}</b></td>"
            f"<td>Incorrect predictions<br><b>{r['incorrect_predictions']}</b></td>"
            f"<td>Missed detections<br><b>{r['missed_detections']}</b></td>"
            f"<td>Brand right, box wrong<br><b>{r['brand_correct_location_wrong']}</b></td>"
            f"<td>False detections (unknown brands)<br><b>{r['false_detections_untrained']}</b></td>"
            f"<td>Avg confidence<br><b>{r['average_confidence']:.2f}</b></td>"
            f"<td>Avg conf correct / wrong<br><b>{conf_c} / {conf_w}</b></td></tr></table>"
            f"TP {r['tp']} · FP {r['fp']} · FN {r['fn']} (IoU ≥ {r['options']['iou_threshold']}) · "
            f"Recognition over all brands incl. untrained: {pct(r['overall_recognition_accuracy'])}" + box_note)
        self._fill_images()
        fill_table(self.brand_table, [[b["brand"], "" if b["in_model"] is None else ("Yes" if b["in_model"] else "No"),
                                       b["images"], b["recognised"], f"{b['recognition_accuracy']:.1%}", b["tp"],
                                       b["fp"], b["fn"], b["missed"], b["most_confused_with"]]
                                      for b in r["per_brand"]])

    def _fill_images(self):
        if not self.report:
            return
        wanted = self.status_filter.currentData()
        rows, keys = [], []
        for index, r in enumerate(self.report["results"]):
            if wanted and r["status"] != wanted:
                continue
            top = r.get("top") or {}
            rows.append([Path(r["image"]).name, r.get("true_brand", ""), r.get("true_brand_id", ""),
                         top.get("class", "NO DETECTION"), top.get("class_id", ""),
                         f"{top['confidence']:.2f}" if top else "", "Yes" if r.get("recognition_correct") else "No",
                         len(r.get("truth", {}).get("boxes", [])), len(r.get("tp", [])), len(r.get("fp", [])),
                         len(r.get("fn", [])), f"{r.get('best_iou_any_class', 0):.2f}", r["status"]])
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
        self.preview_label.setPixmap(_pixmap(img).scaled(self.preview_label.width(),
                                                         max(300, self.preview_label.height()),
                                                         Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def export(self):
        if not self.report:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export image accuracy", "image_accuracy.csv", "CSV (*.csv)")
        if path:
            ia.export_csv(self.report, path)
            QMessageBox.information(self, "Export", f"Saved {path}")
