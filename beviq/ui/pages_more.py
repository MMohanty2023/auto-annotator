"""Model Configuration, Review, Export, Processing History and Settings pages."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
                             QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QSpinBox,
                             QSplitter, QVBoxLayout, QWidget)

from beviq.ai import models as model_registry
from beviq.ai.pipeline import PipelineOptions, annotate_image
from beviq.core.image_io import read_image
from beviq.core.settings import load_settings, save_settings, workspace_dir
from beviq.data.brands import format_brand_id
from beviq.data.store import CATEGORIES, CATEGORY_LABELS
from beviq import evaluation, export as exporter, training
from .common import (Bridge, button, dataset_combo, fill_table, make_table, refresh_dataset_combo, row,
                     run_in_thread, selected_keys, title)


# ============================================================ Model configuration
class ModelsPage(QWidget):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.trainer = None
        lay = QVBoxLayout(self)
        lay.addWidget(title("Model Configuration", "Status is shown honestly: a model is only 'available' when "
                            "its weights exist and load. No predictions are ever invented."))
        self.rows = {}
        box = QGroupBox("Models")
        form = QFormLayout(box)
        for role in ("logo", "packaging", "segmentation"):
            path = QLineEdit()
            conf = QDoubleSpinBox()
            conf.setRange(0.01, 0.99)
            conf.setSingleStep(0.05)
            status = QLabel()
            status.setWordWrap(True)
            status.setObjectName("muted")
            widgets = [path, button("Browse", lambda _, p=path: self._browse(p))]
            if role != "segmentation":
                widgets += ["confidence:", conf]
            else:
                widgets.append(button("⬇ Download / check SAM", self._download_sam))
            form.addRow(model_registry.ROLES[role] + ":", row(*widgets))
            form.addRow("", status)
            self.rows[role] = (path, conf, status)
        self.ocr_threshold = QSpinBox()
        self.ocr_threshold.setRange(50, 100)
        self.ocr_conf = QDoubleSpinBox()
        self.ocr_conf.setRange(0.01, 0.99)
        self.ocr_conf.setSingleStep(0.05)
        self.ocr_status = QLabel()
        self.ocr_status.setObjectName("muted")
        form.addRow("OCR (EasyOCR):", row("text confidence:", self.ocr_conf, "brand match threshold (%):",
                                          self.ocr_threshold, None))
        form.addRow("", self.ocr_status)
        self.device = QComboBox()
        self.device.addItem("CPU", "cpu")
        self.device.addItem("GPU (CUDA)", "cuda")
        self.gpu_label = QLabel()
        form.addRow("Device:", row(self.device, self.gpu_label, None))
        form.addRow(row(button("💾 Save model settings", self._save, "primary"), None))
        lay.addWidget(box)

        train = QGroupBox("Train / validate / evaluate")
        tform = QFormLayout(train)
        self.target = QComboBox()
        for key, spec in training.TARGETS.items():
            self.target.addItem(spec["label"], key)
        self.dataset = dataset_combo(store, include_all=True)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 1000)
        self.epochs.setValue(50)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(320, 1280)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(640)
        tform.addRow("Train:", row(self.target, "data:", self.dataset, "epochs:", self.epochs, "image size:", self.imgsz))
        tform.addRow(row(button("🏋 Train on approved annotations", self._train, "primary"),
                         button("⏹ Stop training", self._stop),
                         button("✔ Validate configured model", self._validate),
                         button("📊 Evaluate AI vs reviewed ground truth", self._evaluate), None))
        self.train_progress = QProgressBar()
        tform.addRow(self.train_progress)
        lay.addWidget(train)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        lay.addWidget(self.output, 1)

    def refresh(self):
        cfg = model_registry.model_config()
        for role, (path, conf, status) in self.rows.items():
            path.setText(cfg[role].get("path", ""))
            conf.setValue(float(cfg[role].get("confidence", 0.35) or 0.35))
            st = model_registry.role_status(role)
            mark = {"available": "✅ Available", "not_configured": "⚪ Not configured",
                    "not_downloaded": "⬇ Not downloaded", "missing": "❌ Missing", "error": "❌ Error"}[st["state"]]
            status.setText(f"{mark}: {st['detail']}")
        self.ocr_conf.setValue(float(cfg["ocr"].get("confidence", 0.25)))
        self.ocr_threshold.setValue(int(cfg["ocr"].get("match_threshold", 80)))
        self.ocr_status.setText(model_registry.role_status("ocr")["detail"])
        self.device.setCurrentIndex(max(0, self.device.findData(cfg.get("device", "cpu"))))
        self.gpu_label.setText("CUDA GPU detected" if model_registry.gpu_available() else
                               "No CUDA GPU on this computer: CPU will be used")
        refresh_dataset_combo(self.dataset, self.store, include_all=True)

    def _browse(self, line):
        path, _ = QFileDialog.getOpenFileName(self, "Select model weights", "", "Model (*.pt *.onnx)")
        if path:
            line.setText(os.path.normpath(path))

    def _save(self):
        cfg = model_registry.model_config()
        for role, (path, conf, _) in self.rows.items():
            cfg[role]["path"] = path.text().strip()
            cfg[role]["confidence"] = conf.value()
        cfg["ocr"]["confidence"] = self.ocr_conf.value()
        cfg["ocr"]["match_threshold"] = self.ocr_threshold.value()
        cfg["device"] = self.device.currentData()
        model_registry.save_model_config(cfg)
        model_registry.clear_cache()
        self.refresh()

    def _download_sam(self):
        self.output.appendPlainText("Downloading MobileSAM (about 40 MB)…")
        run_in_thread(model_registry.download_segmentation_model,
                      lambda path: (self.output.appendPlainText(f"✅ Segmentation model ready: {path}"),
                                    self._set_role_path("segmentation", path)))

    def _set_role_path(self, role, path):
        cfg = model_registry.model_config()
        cfg[role]["path"] = path
        model_registry.save_model_config(cfg)
        model_registry.clear_cache()
        self.refresh()

    def _train(self):
        target = self.target.currentData()
        try:
            report = training.prepare(self.store, target, self.dataset.currentData())
        except Exception as exc:
            QMessageBox.warning(self, "Training", str(exc))
            return
        spec = training.TARGETS[target]
        base = str(model_registry.MODELS_DIR / ("yolo11n-seg.pt" if spec.get("seg") else "yolo11n.pt"))
        self.output.appendPlainText(f"Training data: {report['images']} images, {report['annotations']} boxes, "
                                    f"{report['classes']} classes -> {report['data_yaml']}\nBase model: {base}"
                                    " (downloaded automatically if missing)")
        bridge = Bridge()
        bridge.progress.connect(lambda e, t, m: (self.train_progress.setRange(0, t), self.train_progress.setValue(e),
                                                 self.output.appendPlainText(f"epoch {e}/{t} {m}")))
        bridge.done.connect(lambda r: self._trained(r, target))
        self.trainer = training.Trainer(report["data_yaml"], base, self.epochs.value(), self.imgsz.value(),
                                        model_registry.device(),
                                        on_epoch=lambda e, t, m: bridge.progress.emit(
                                            e, t, ", ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in m.items()
                                                            if "mAP" in k or "precision" in k or "recall" in k)),
                                        on_done=bridge.done.emit, segmentation=bool(spec.get("seg")))
        self._bridge = bridge
        self.trainer.start()

    def _stop(self):
        if self.trainer:
            self.trainer.stop()
            self.output.appendPlainText("Stop requested: training ends after the current epoch.")

    def _trained(self, result, target):
        if not result.get("ok"):
            self.output.appendPlainText(f"❌ Training failed: {result.get('error')}")
            return
        self.output.appendPlainText(f"✅ Training finished. Weights: {result['weights']}\n"
                                    f"Validation: {json.dumps(result['metrics'], indent=2)}")
        role = "logo" if target in ("logo", "segmentation") else "packaging"
        if result["weights"] and QMessageBox.question(
                self, "Use new model?", f"Use the trained weights as the {role} model?",
                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self._set_role_path(role, result["weights"])

    def _validate(self):
        roles = [r for r in ("logo", "packaging") if model_registry.role_status(r)["state"] == "available"]
        if not roles:
            QMessageBox.information(self, "Validate", "No YOLO model is configured.")
            return
        role, ok = QInputDialog.getItem(self, "Validate", "Model:", roles, 0, False)
        if not ok:
            return
        target = "logo" if role == "logo" else "packaging"
        try:
            report = training.prepare(self.store, target, self.dataset.currentData())
        except Exception as exc:
            QMessageBox.warning(self, "Validate", str(exc))
            return
        weights = model_registry.model_config()[role]["path"]
        self.output.appendPlainText(f"Validating {weights} on {report['annotations']} approved boxes…")
        run_in_thread(lambda: training.validate(weights, report["data_yaml"], model_registry.device()),
                      lambda m: self.output.appendPlainText("Validation: " + json.dumps(m, indent=2)))

    def _evaluate(self):
        result = evaluation.evaluate(self.store, self.dataset.currentData())
        lines = [f"Evaluated {result['images_evaluated']} fully reviewed image(s) "
                 f"(IoU >= {result['iou_threshold']}). Ground truth = human-approved annotations only.",
                 f"mAP@50: {result['map50']:.3f}"]
        for cat, d in result["detection"].items():
            lines.append(f"  {cat}: precision {d['precision']:.3f}  recall {d['recall']:.3f}  F1 {d['f1']:.3f}  "
                         f"AP50 {d['ap50']:.3f}  mean IoU {d['mean_iou']:.3f}  (TP {d['tp']}, FP {d['fp']}, FN {d['fn']})")
        c = result["classification"]
        lines.append(f"Brand classification: accuracy {c['accuracy']:.3f} on {c['pairs']} matched boxes")
        for brand, m in c["per_brand"].items():
            lines.append(f"    {brand}: precision {m['precision']:.3f} recall {m['recall']:.3f}")
        lines.append(f"  Confusion (truth -> predicted): {json.dumps(c['confusion'])}")
        o = result["ocr"]
        lines.append("OCR: " + (f"CER {o['cer']:.3f}, WER {o['wer']:.3f}, brand identification rate "
                                f"{o['brand_identification_rate']:.3f} ({o['pairs']} pairs)" if o["pairs"] else
                                "no reviewed brand-name predictions yet"))
        s = result["segmentation"]
        lines.append("Segmentation: " + (f"mask IoU {s['mask_iou']:.3f}, Dice {s['dice']:.3f} ({s['pairs']} pairs)"
                                         if s["pairs"] else "no reviewed polygon predictions yet"))
        if result["images_evaluated"] == 0:
            lines.append("\nNothing to evaluate yet: run AI, then approve/reject/correct every annotation "
                         "on some images in Review.")
        self.output.setPlainText("\n".join(lines))


# ===================================================================== Review
class ReviewPage(QWidget):
    open_image = pyqtSignal(int)
    changed = pyqtSignal()

    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        lay.addWidget(title("Review Annotations", "Approve, reject, correct or re-run AI predictions. "
                            "Uncertain predictions are never marked verified automatically."))
        self.dataset = dataset_combo(store, include_all=True)
        self.status = QComboBox()
        self.status.addItems(["pending", "approved", "rejected", "all"])
        self.source = QComboBox()
        self.source.addItems(["all sources", "ai", "manual", "imported"])
        self.category = QComboBox()
        self.category.addItem("all categories", None)
        for c in CATEGORIES + ["unspecified"]:
            self.category.addItem(CATEGORY_LABELS[c], c)
        self.low_conf = QDoubleSpinBox()
        self.low_conf.setRange(0, 1)
        self.low_conf.setSingleStep(0.05)
        self.low_conf.setSpecialValueText("off")
        self.unknown = QCheckBox("Unknown brands only")
        for w in (self.dataset, self.status, self.source, self.category):
            w.currentIndexChanged.connect(self.refresh_table)
        self.low_conf.valueChanged.connect(self.refresh_table)
        self.unknown.toggled.connect(self.refresh_table)
        lay.addWidget(row("Dataset:", self.dataset, "Status:", self.status, self.source, self.category,
                          "Confidence below:", self.low_conf, self.unknown, None))
        lay.addWidget(row(button("✔ Approve selected", lambda: self._status("approved"), "success"),
                          button("✖ Reject selected", lambda: self._status("rejected")),
                          button("🗑 Delete selected", self._delete, "danger"),
                          button("🏷 Assign brand…", self._assign_brand),
                          button("✏ Edit in editor", self._edit),
                          button("🤖 Re-run AI on these images", self._rerun),
                          button("🖼 Use as logo reference", self._as_logo), None))
        split = QSplitter()
        self.table = make_table(["ID", "Image", "Category", "Brand ID", "Brand", "Packaging", "Volume", "Shape",
                                 "Confidence", "Source", "Status", "Method"])
        self.table.itemSelectionChanged.connect(self._preview)
        self.table.doubleClicked.connect(self._edit)
        split.addWidget(self.table)
        side = QWidget()
        side_lay = QVBoxLayout(side)
        self.preview = QLabel("Select an annotation")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumWidth(380)
        self.original = QLabel()
        self.original.setAlignment(Qt.AlignCenter)
        self.details = QLabel()
        self.details.setWordWrap(True)
        side_lay.addWidget(QLabel("Annotated image:"))
        side_lay.addWidget(self.preview, 2)
        side_lay.addWidget(QLabel("Original region:"))
        side_lay.addWidget(self.original, 1)
        side_lay.addWidget(self.details)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        lay.addWidget(split, 1)
        self.count = QLabel()
        lay.addWidget(self.count)

    def refresh(self):
        refresh_dataset_combo(self.dataset, self.store, include_all=True)
        self.refresh_table()

    def refresh_table(self):
        status = None if self.status.currentText() == "all" else self.status.currentText()
        source = None if self.source.currentIndex() == 0 else self.source.currentText()
        anns = self.store.annotations(status=status, source=source, category=self.category.currentData(),
                                      dataset_id=self.dataset.currentData(),
                                      unknown_brand=self.unknown.isChecked(),
                                      max_confidence=self.low_conf.value() or None)
        brands = {b["id"]: b["name"] for b in self.store.brands.all()}
        images = {}
        rows = []
        for a in anns[:5000]:
            if a["image_id"] not in images:
                images[a["image_id"]] = self.store.image(a["image_id"])
            img = images[a["image_id"]]
            rows.append([a["id"], os.path.basename(img["path"]) if img else "?", a["category"],
                         format_brand_id(a["brand_id"]), brands.get(a["brand_id"], "Unknown"), a["packaging"],
                         a["volume_ml"] or "", a["shape"],
                         "" if a["confidence"] is None else f"{a['confidence']:.2f}", a["source"], a["status"],
                         a["method"]])
        fill_table(self.table, rows, keys=[a["id"] for a in anns[:5000]])
        self.count.setText(f"{len(anns)} annotation(s)" + (" (showing first 5000)" if len(anns) > 5000 else ""))

    def _selected(self):
        return [self.store.annotation(k) for k in selected_keys(self.table) if self.store.annotation(k)]

    def _preview(self):
        anns = self._selected()
        if not anns:
            return
        a = anns[0]
        image = self.store.image(a["image_id"])
        img = read_image(image["path"])
        if img is None:
            self.preview.setText("Cannot open image")
            return
        h, w = img.shape[:2]
        vis = img.copy()
        colors = {"brand_name": (235, 99, 37), "brand_symbol": (38, 38, 220), "packaging": (74, 163, 22)}
        for other in self.store.annotations(a["image_id"]):
            if other["status"] == "rejected" and other["id"] != a["id"]:
                continue
            thick = max(2, w // 200) * (2 if other["id"] == a["id"] else 1)
            color = colors.get(other["category"], (200, 50, 150))
            if other["shape"] == "bbox":
                x1, y1, x2, y2 = other["coords"]
                cv2.rectangle(vis, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), color, thick)
            else:
                import numpy as np
                pts = np.array([[x * w, y * h] for x, y in other["coords"]], np.int32)
                cv2.polylines(vis, [pts], True, color, thick)
        self.preview.setPixmap(_pixmap(vis).scaled(self.preview.width(), max(200, self.preview.height()),
                                                   Qt.KeepAspectRatio, Qt.SmoothTransformation))
        from beviq.data.store import bbox_of
        x1, y1, x2, y2 = bbox_of(a["shape"], a["coords"])
        crop = img[int(y1 * h):max(int(y2 * h), int(y1 * h) + 1), int(x1 * w):max(int(x2 * w), int(x1 * w) + 1)]
        if crop.size:
            self.original.setPixmap(_pixmap(crop).scaled(360, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        brand = self.store.brands.get(a["brand_id"]) if a["brand_id"] else None
        self.details.setText(f"Brand: {brand['name'] if brand else 'Unknown'} (ID {format_brand_id(a['brand_id'])})\n"
                             f"Category: {a['category']} · {a['shape']} · source {a['source']} · {a['status']}\n"
                             f"Packaging: {a['packaging'] or '-'} · volume: {a['volume_ml'] or '-'} ml\n"
                             f"Confidence: {a['confidence'] if a['confidence'] is not None else '-'}\n"
                             f"Method: {a['method']}\nOCR text: {a['text'] or '-'}\nFile: {image['path']}")

    def _status(self, status):
        ids = selected_keys(self.table)
        if ids:
            self.store.set_status(ids, status)
            self.refresh_table()
            self.changed.emit()

    def _delete(self):
        ids = selected_keys(self.table)
        if ids and QMessageBox.question(self, "Delete", f"Delete {len(ids)} annotation(s)? AI predictions are "
                                        "better rejected (kept for evaluation).", QMessageBox.Yes | QMessageBox.No,
                                        QMessageBox.No) == QMessageBox.Yes:
            self.store.delete_annotations(ids)
            self.refresh_table()
            self.changed.emit()

    def _assign_brand(self):
        anns = self._selected()
        if not anns:
            return
        brands = self.store.brands.all(include_inactive=False)
        labels = [f"{b['code']} · {b['name']}" for b in brands] + ["➕ Create new brand…"]
        choice, ok = QInputDialog.getItem(self, "Assign brand", f"Brand for {len(anns)} annotation(s):",
                                          labels, 0, True)
        if not ok:
            return
        if choice == labels[-1] or choice not in labels:
            name = choice if choice not in labels else QInputDialog.getText(self, "New brand", "Brand name:")[0]
            if not name.strip():
                return
            try:
                brand_id = self.store.brands.add(name.strip())["id"]
            except ValueError as exc:
                QMessageBox.warning(self, "New brand", str(exc))
                return
        else:
            brand_id = brands[labels.index(choice)]["id"]
        for a in anns:
            self.store.update_annotation(a["id"], brand_id=brand_id)
        self.refresh_table()
        self.changed.emit()

    def _edit(self):
        anns = self._selected()
        if anns:
            self.open_image.emit(anns[0]["image_id"])

    def _rerun(self):
        anns = self._selected()
        image_ids = sorted({a["image_id"] for a in anns})
        if not image_ids:
            return
        mode, ok = QInputDialog.getItem(self, "Re-run AI", "Mode:", ["name_symbol", "name", "symbol",
                                                                      "packaging", "all"], 0, False)
        if not ok:
            return

        def work():
            total = 0
            for image_id in image_ids:
                image = self.store.image(image_id)
                total += self.store.replace_ai_annotations(
                    image_id, annotate_image(image["path"], self.store, PipelineOptions(mode=mode), image["folder"]))
            return total
        run_in_thread(work, lambda n: (QMessageBox.information(
            self, "Re-run AI", f"{n} new AI annotation(s) on {len(image_ids)} image(s). Manual and approved "
            "annotations were kept."), self.refresh_table(), self.changed.emit()))

    def _as_logo(self):
        anns = [a for a in self._selected() if a["brand_id"]]
        if not anns:
            QMessageBox.information(self, "Logo reference", "Select annotations that have a brand.")
            return
        from beviq.data.store import bbox_of
        saved = 0
        for a in anns:
            image = self.store.image(a["image_id"])
            img = read_image(image["path"])
            h, w = img.shape[:2]
            x1, y1, x2, y2 = bbox_of(a["shape"], a["coords"])
            crop = img[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            if crop.size == 0:
                continue
            tmp = workspace_dir() / "logos" / "_tmp.png"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tmp), crop)
            self.store.brands.add_logo(a["brand_id"], tmp, workspace_dir() / "logos")
            tmp.unlink(missing_ok=True)
            saved += 1
        QMessageBox.information(self, "Logo reference", f"Saved {saved} logo reference image(s) to Master Brands.")


def _pixmap(bgr) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


# ===================================================================== Export
class ExportPage(QWidget):
    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        lay.addWidget(title("Export", "Exports go to a separate folder; the original dataset is never touched."))
        box = QGroupBox("Export settings")
        form = QFormLayout(box)
        self.dataset = dataset_combo(store, include_all=True)
        self.format = QComboBox()
        for k, v in exporter.FORMATS.items():
            self.format.addItem(v, k)
        self.scheme = QComboBox()
        for k, v in exporter.SCHEMES.items():
            self.scheme.addItem(v, k)
        self.statuses = QComboBox()
        self.statuses.addItem("Approved only (recommended for training)", ["approved"])
        self.statuses.addItem("Approved + pending", ["approved", "pending"])
        self.statuses.addItem("Everything (incl. rejected)", ["approved", "pending", "rejected"])
        self.categories = {c: QCheckBox(CATEGORY_LABELS[c]) for c in CATEGORIES + ["unspecified"]}
        for c, cb in self.categories.items():
            cb.setChecked(c != "unspecified")
        self.val = QDoubleSpinBox()
        self.val.setRange(0, 0.5)
        self.val.setSingleStep(0.05)
        self.val.setValue(0.2)
        self.copy = QCheckBox("Copy images into the export (images/ + labels/ dataset folder)")
        self.copy.setChecked(True)
        self.empty = QCheckBox("Include images without annotations (negatives)")
        self.empty.setChecked(True)
        self.out = QLineEdit(str(workspace_dir() / "exports"))
        form.addRow("Dataset:", self.dataset)
        form.addRow("Format:", self.format)
        form.addRow("YOLO classes:", self.scheme)
        form.addRow("Annotations:", self.statuses)
        form.addRow("Categories:", row(*self.categories.values(), None))
        form.addRow("Validation split:", self.val)
        form.addRow("", self.copy)
        form.addRow("", self.empty)
        form.addRow("Output folder:", row(self.out, button("Browse", self._browse)))
        form.addRow(row(button("📦 Export", self._export, "primary"), None))
        lay.addWidget(box)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        lay.addWidget(self.result, 1)

    def refresh(self):
        refresh_dataset_combo(self.dataset, self.store, include_all=True)

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Output folder")
        if folder:
            self.out.setText(folder)

    def _export(self):
        import time
        fmt = self.format.currentData()
        out = Path(self.out.text().strip()) / f"{fmt}_{time.strftime('%Y%m%d_%H%M%S')}"
        cats = {c for c, cb in self.categories.items() if cb.isChecked()}
        try:
            report = exporter.export(self.store, out, fmt, dataset_id=self.dataset.currentData(),
                                     scheme=self.scheme.currentData(), statuses=set(self.statuses.currentData()),
                                     categories=cats, val_ratio=self.val.value(), copy_images=self.copy.isChecked(),
                                     include_empty=self.empty.isChecked())
        except Exception as exc:
            QMessageBox.warning(self, "Export", str(exc))
            return
        self.store.start_run("export", self.dataset.currentData(), mode=fmt, settings=report, output=str(out))
        self.result.setPlainText(json.dumps(report, indent=2))


# ==================================================================== History
class HistoryPage(QWidget):
    review_dataset = pyqtSignal(object)

    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        lay.addWidget(title("Processing History", "Every auto-annotation, import, export and training run."))
        lay.addWidget(row(button("⟳ Refresh", self.refresh), button("Reopen in Review", self._reopen), None))
        split = QSplitter(Qt.Vertical)
        self.table = make_table(["Run", "Kind", "Started", "Finished", "Status", "Dataset", "Mode", "Images",
                                 "OK", "Failed", "Annotations", "Duration", "Output"])
        self.table.itemSelectionChanged.connect(self._details)
        split.addWidget(self.table)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        split.addWidget(self.detail)
        lay.addWidget(split, 1)

    def refresh(self):
        from datetime import datetime
        datasets = {d["id"]: d["name"] for d in self.store.datasets()}
        runs = self.store.runs()
        rows = []
        for r in runs:
            duration = ""
            if r["finished_at"]:
                secs = (datetime.fromisoformat(r["finished_at"]) - datetime.fromisoformat(r["started_at"])).total_seconds()
                duration = f"{secs:.0f}s"
            rows.append([r["id"], r["kind"], r["started_at"], r["finished_at"] or "", r["status"],
                         datasets.get(r["dataset_id"], ""), r["mode"], r["total"], r["succeeded"], r["failed"],
                         r["annotations"], duration, r["output"]])
        fill_table(self.table, rows, keys=[r["id"] for r in runs])

    def _selected(self):
        keys = selected_keys(self.table)
        return next((r for r in self.store.runs() if keys and r["id"] == keys[0]), None)

    def _details(self):
        r = self._selected()
        if r:
            self.detail.setPlainText(f"Models: {r['models']}\nSettings: {r['settings']}\n\n"
                                     f"Errors:\n{r['error_report'] or 'none'}")

    def _reopen(self):
        r = self._selected()
        if r:
            self.review_dataset.emit(r["dataset_id"])


# =================================================================== Settings
class SettingsPage(QWidget):
    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        lay.addWidget(title("Settings", "Stored in beviq_settings.json next to the program."))
        box = QGroupBox("General")
        form = QFormLayout(box)
        self.workspace = QLineEdit()
        self.default_dataset = QLineEdit()
        self.languages = QLineEdit()
        form.addRow("Workspace (database, backups, exports):", row(self.workspace, button("Browse",
                    lambda: self._browse(self.workspace))))
        form.addRow("Default dataset for the Grid Tool:", row(self.default_dataset, button("Browse",
                    lambda: self._browse(self.default_dataset))))
        form.addRow("OCR languages (comma separated, e.g. en,hi):", self.languages)
        form.addRow(row(button("💾 Save settings", self._save, "primary"), None))
        note = QLabel("Changing the workspace takes effect after restarting the app (a new database is created "
                      "there). Backups and undo records stay in the old workspace.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        form.addRow(note)
        lay.addWidget(box)
        lay.addStretch()

    def refresh(self):
        s = load_settings()
        self.workspace.setText(str(s.get("workspace_dir", workspace_dir())))
        self.default_dataset.setText(s.get("default_dataset_path", ""))
        self.languages.setText(",".join(model_registry.model_config()["ocr"].get("languages", ["en"])))

    def _browse(self, line):
        folder = QFileDialog.getExistingDirectory(self, "Select folder")
        if folder:
            line.setText(os.path.normpath(folder))

    def _save(self):
        s = load_settings()
        s["workspace_dir"] = self.workspace.text().strip()
        s["default_dataset_path"] = self.default_dataset.text().strip()
        save_settings(s)
        cfg = model_registry.model_config()
        cfg["ocr"]["languages"] = [l.strip() for l in self.languages.text().split(",") if l.strip()] or ["en"]
        model_registry.save_model_config(cfg)
        QMessageBox.information(self, "Settings", "Saved.")
