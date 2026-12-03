"""Dashboard, Auto Annotation, Dataset Management and Master Brands pages."""

from __future__ import annotations

import os
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                             QPlainTextEdit, QProgressBar, QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget)

from beviq.ai.models import gpu_available, role_status
from beviq.ai.pipeline import MODES, BulkAnnotator, BulkJob, PipelineOptions
from beviq.core.settings import workspace_dir
from beviq.data.validation import find_duplicates, validate_folder
from beviq import export as exporter
from .common import (Bridge, button, dataset_combo, fill_table, make_table, refresh_dataset_combo, row,
                     run_in_thread, selected_keys, tile, title)


# =================================================================== Dashboard
class DashboardPage(QWidget):
    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        self.dataset = dataset_combo(store, include_all=True)
        self.dataset.currentIndexChanged.connect(self.refresh)
        lay.addWidget(row(title("Dashboard", "Live statistics from the annotation database."), None,
                          "Dataset:", self.dataset, button("⟳ Refresh", self.refresh)))
        grid = QGridLayout()
        self.tiles = {}
        specs = [("total_images", "Total images"), ("processed_images", "Processed images"),
                 ("remaining_images", "Remaining images"), ("failed_images", "Failed images"),
                 ("brand_name", "Brand-name annotations"), ("brand_symbol", "Symbol annotations"),
                 ("packaging", "Packaging annotations"), ("unspecified", "Imported (unspecified)"),
                 ("bbox", "Bounding boxes"), ("polygon", "Polygons"), ("approved", "Approved"),
                 ("rejected", "Rejected"), ("pending", "Pending review"), ("unknown_brands", "Unknown brands"),
                 ("images_per_second", "Processing speed (img/s)"), ("average_confidence", "Average confidence")]
        for i, (key, label) in enumerate(specs):
            frame, value = tile(label)
            self.tiles[key] = value
            grid.addWidget(frame, i // 4, i % 4)
        lay.addLayout(grid)
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.figure = Figure(figsize=(12, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay.addWidget(self.canvas, 1)

    def refresh(self):
        refresh_dataset_combo(self.dataset, self.store, include_all=True)
        s = self.store.stats(self.dataset.currentData())
        for key, label in self.tiles.items():
            value = s.get(key)
            if key == "average_confidence":
                label.setText("–" if value is None else f"{value:.2f}")
            elif key == "images_per_second":
                label.setText("–" if value is None else f"{value:.2f}")
            else:
                label.setText(str(value))
        f = self.figure
        f.clear()
        palette = ["#4f46e5", "#dc2626", "#16a34a", "#9333ea", "#f59e0b", "#0891b2"]

        ax = f.add_subplot(1, 5, 1)
        cats = ["brand_name", "brand_symbol", "packaging", "unspecified"]
        ax.bar(["Name", "Symbol", "Pack", "Imported"], [s[c] for c in cats], color=palette[:4])
        ax.set_title("Annotation categories", fontsize=9)

        ax = f.add_subplot(1, 5, 2)
        done, left = s["processed_images"], s["remaining_images"]
        if done + left:
            ax.pie([done, left], labels=["Processed", "Remaining"], colors=["#4f46e5", "#e2e8f0"],
                   autopct="%1.0f%%", textprops={"fontsize": 8})
        ax.set_title("Processing progress", fontsize=9)

        ax = f.add_subplot(1, 5, 3)
        brands = s["brand_distribution"].most_common(12)
        if brands:
            ax.barh([b for b, _ in brands][::-1], [n for _, n in brands][::-1], color="#4f46e5")
        ax.tick_params(labelsize=7)
        ax.set_title("Brand distribution", fontsize=9)

        ax = f.add_subplot(1, 5, 4)
        packs = s["packaging_distribution"].most_common(8)
        if packs:
            ax.barh([p.replace("_", " ") for p, _ in packs][::-1], [n for _, n in packs][::-1], color="#16a34a")
        ax.tick_params(labelsize=7)
        ax.set_title("Packaging types", fontsize=9)

        ax = f.add_subplot(1, 5, 5)
        ax.bar(["Approved", "Rejected", "Pending"], [s["approved"], s["rejected"], s["pending"]],
               color=["#16a34a", "#dc2626", "#f59e0b"])
        ax.set_title("Review status", fontsize=9)
        for axis in f.axes:
            axis.tick_params(labelsize=7)
        self.canvas.draw_idle()


# ============================================================== Auto annotation
class AutoAnnotationPage(QWidget):
    finished = pyqtSignal()

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.engine = None
        self.bridge = None
        lay = QVBoxLayout(self)
        lay.addWidget(title("Auto Annotation", "Bulk AI annotation of a whole dataset. Results are stored as "
                            "'pending' for review; manual and approved annotations are never overwritten. "
                            "Original images and label files are never modified."))
        form_box = QGroupBox("1–6 · Setup")
        form = QFormLayout(form_box)
        self.dataset = dataset_combo(store)
        form.addRow("1. Dataset:", row(self.dataset, button("Import folder…", self._import)))
        self.mode = QComboBox()
        for key, label in MODES.items():
            self.mode.addItem(label, key)
        form.addRow("2. Annotation mode:", self.mode)
        self.model_status = QLabel()
        self.model_status.setWordWrap(True)
        self.model_status.setObjectName("muted")
        form.addRow("3. AI models:", self.model_status)
        self.min_conf = QDoubleSpinBox()
        self.min_conf.setRange(0, 0.99)
        self.min_conf.setSingleStep(0.05)
        self.min_conf.setValue(0.0)
        form.addRow("4. Minimum confidence to keep:", self.min_conf)
        self.segmentation = QCheckBox("Polygons for symbols/packaging (SAM)")
        self.volume = QCheckBox("Extract packaging volume (ml / L)")
        self.volume.setChecked(True)
        self.fallbacks = QCheckBox("Extra OCR passes for hard images (slower)")
        self.skip = QCheckBox("Skip images that already have annotations")
        self.skip.setChecked(True)
        self.scope = QComboBox()
        self.scope.addItems(["All images in dataset", "Only unannotated images", "Only failed images",
                             "One folder (brand)…"])
        form.addRow("Options:", row(self.segmentation, self.volume))
        form.addRow("", row(self.fallbacks, self.skip))
        form.addRow("Images:", self.scope)
        self.output = QLineEdit(str(workspace_dir() / "auto_annotation_output"))
        form.addRow("6. Output folder (JSON/CSV report):", row(self.output, button("Browse", self._browse_out)))
        lay.addWidget(form_box)

        self.start_btn = button("▶ START AUTO ANNOTATION", self.start, "primary")
        self.pause_btn = button("⏸ Pause", self.pause)
        self.resume_btn = button("▶ Resume", self.resume)
        self.cancel_btn = button("⏹ Cancel", self.cancel, "danger")
        lay.addWidget(row(self.start_btn, self.pause_btn, self.resume_btn, self.cancel_btn, None))
        self.progress = QProgressBar()
        self.progress_label = QLabel("Idle")
        lay.addWidget(self.progress)
        lay.addWidget(self.progress_label)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet("background:#0f172a; color:#e2e8f0; font-family:Consolas; font-size:9pt;")
        lay.addWidget(self.log, 1)
        self._set_running(False)

    def refresh(self):
        refresh_dataset_combo(self.dataset, self.store)
        lines = []
        for role in ("ocr", "logo", "packaging", "segmentation"):
            st = role_status(role)
            mark = {"available": "✅", "not_configured": "⚪", "not_downloaded": "⬇", "missing": "❌",
                    "error": "❌"}.get(st["state"], "•")
            lines.append(f"{mark} {role}: {st['detail']}")
        lines.append(f"Device: {'GPU available' if gpu_available() else 'CPU only (no CUDA GPU found)'}")
        self.model_status.setText("\n".join(lines))

    def _import(self):
        folder = QFileDialog.getExistingDirectory(self, "Select dataset folder (contains brand folders)")
        if folder:
            DatasetPage.import_folder(self, self.store, folder, self.refresh)

    def _browse_out(self):
        folder = QFileDialog.getExistingDirectory(self, "Select output folder")
        if folder:
            self.output.setText(folder)

    def _set_running(self, running, paused=False):
        self.start_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running and not paused)
        self.resume_btn.setEnabled(running and paused)
        self.cancel_btn.setEnabled(running)

    def start(self):
        dataset_id = self.dataset.currentData()
        if not dataset_id:
            QMessageBox.warning(self, "Auto Annotation", "Import a dataset first.")
            return
        scope = self.scope.currentIndex()
        status = {1: "unannotated", 2: "failed"}.get(scope)
        folder = None
        if scope == 3:
            folders = sorted({i["folder"] for i in self.store.images(dataset_id)})
            from PyQt5.QtWidgets import QInputDialog
            folder, ok = QInputDialog.getItem(self, "Folder", "Brand folder:", folders, 0, False)
            if not ok:
                return
        images = self.store.images(dataset_id, status=status, folder=folder)
        if not images:
            QMessageBox.information(self, "Auto Annotation", "No images match this selection.")
            return
        if self.segmentation.isChecked() and role_status("segmentation")["state"] != "available":
            QMessageBox.warning(self, "Segmentation", "The SAM model is not downloaded yet. Download it in "
                                "Model Configuration, or untick the polygon option.")
            return
        options = PipelineOptions(mode=self.mode.currentData(), use_segmentation=self.segmentation.isChecked(),
                                  extract_volume=self.volume.isChecked(), ocr_fallbacks=self.fallbacks.isChecked(),
                                  min_confidence=self.min_conf.value())
        job = BulkJob([i["id"] for i in images], options, skip_annotated=self.skip.isChecked(),
                      dataset_id=dataset_id)
        self.bridge = Bridge()
        self.bridge.progress.connect(self._on_progress)
        self.bridge.log.connect(self.log.appendPlainText)
        self.bridge.done.connect(self._on_done)
        self.engine = BulkAnnotator(self.store, job, on_progress=self.bridge.progress.emit,
                                    on_log=self.bridge.log.emit, on_done=self.bridge.done.emit)
        self.progress.setRange(0, len(images))
        self.progress.setValue(0)
        self.log.appendPlainText(f"▶ {MODES[options.mode]} on {len(images)} image(s) "
                                 f"({time.strftime('%H:%M:%S')}). First OCR use downloads its models.")
        self._set_running(True)
        self.engine.start()

    def pause(self):
        if self.engine:
            self.engine.pause()
            self.progress_label.setText("Paused")
            self._set_running(True, paused=True)

    def resume(self):
        if self.engine:
            self.engine.resume()
            self._set_running(True)

    def cancel(self):
        if self.engine:
            self.engine.cancel()
            self.progress_label.setText("Cancelling after the current image…")

    def _on_progress(self, current, total, message):
        self.progress.setValue(current)
        self.progress_label.setText(f"{current} / {total} · {message}")

    def _on_done(self, result):
        self._set_running(False)
        out = Path(self.output.text().strip() or workspace_dir() / "auto_annotation_output")
        out = out / f"run_{result['run_id']:04d}_{time.strftime('%Y%m%d_%H%M%S')}"
        try:
            dataset_id = self.dataset.currentData()
            exporter.export(self.store, out, "json", dataset_id=dataset_id,
                            statuses={"pending", "approved", "rejected"})
            exporter.export(self.store, out, "csv", dataset_id=dataset_id,
                            statuses={"pending", "approved", "rejected"})
            (out / "errors.txt").write_text("\n".join(result["errors"]) or "No errors", encoding="utf-8")
            report = f"Report: {out}"
        except Exception as exc:
            report = f"Report could not be written: {exc}"
        summary = (f"{result['status'].upper()}: {result['succeeded']} processed, {result['failed']} failed, "
                   f"{result['skipped']} skipped, {result['annotations']} annotations in "
                   f"{result['seconds']:.0f}s. {report}")
        self.log.appendPlainText("✅ " + summary)
        self.progress_label.setText(summary)
        self.engine = None
        self.finished.emit()


# ============================================================ Dataset management
class DatasetPage(QWidget):
    open_image = pyqtSignal(int)
    changed = pyqtSignal()

    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        lay.addWidget(title("Dataset Management", "Datasets are read in place: original images and labels "
                            "are never changed. Existing YOLO labels are imported as unreviewed annotations."))
        self.dataset = dataset_combo(store)
        self.dataset.currentIndexChanged.connect(self.refresh_images)
        lay.addWidget(row("Dataset:", self.dataset, button("➕ Import dataset folder…", self._import, "primary"),
                          button("Re-scan for new images", self._rescan),
                          button("Re-import labels from files", self._reimport,
                                 tooltip="Refresh unreviewed imported boxes from the .txt files "
                                         "(e.g. after annotating in the Grid Tool)"),
                          button("Remove from list", self._remove), None))
        self.summary = QLabel()
        lay.addWidget(self.summary)
        filters = QWidget()
        self.status = QComboBox()
        self.status.addItems(["All", "unannotated", "annotated", "reviewed", "failed"])
        self.brand = QComboBox()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search file name…")
        for w in (self.status, self.brand):
            w.currentIndexChanged.connect(self.refresh_images)
        self.search.textChanged.connect(self.refresh_images)
        lay.addWidget(row("Status:", self.status, "Brand:", self.brand, self.search,
                          button("Validate labels", self._validate), button("Find duplicates", self._duplicates),
                          button("Open in editor", self._open)))
        split = QSplitter(Qt.Vertical)
        self.table = make_table(["Image", "Folder", "Status", "Annotations", "Size", "Error"])
        self.table.doubleClicked.connect(self._open)
        self.table.itemSelectionChanged.connect(self._history)
        split.addWidget(self.table)
        tabs = QTabWidget()
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.hist = make_table(["When", "Action", "Annotation", "Detail"])
        tabs.addTab(self.report, "Validation / duplicates report")
        tabs.addTab(self.hist, "Annotation history (selected image)")
        split.addWidget(tabs)
        lay.addWidget(split, 1)

    def refresh(self):
        refresh_dataset_combo(self.dataset, self.store)
        current = self.brand.currentData()
        self.brand.blockSignals(True)
        self.brand.clear()
        self.brand.addItem("All brands", None)
        for b in self.store.brands.all():
            self.brand.addItem(f"{b['code']} · {b['name']}", b["id"])
        idx = self.brand.findData(current)
        self.brand.setCurrentIndex(idx if idx >= 0 else 0)
        self.brand.blockSignals(False)
        self.refresh_images()

    def refresh_images(self):
        dataset_id = self.dataset.currentData()
        if not dataset_id:
            self.summary.setText("No dataset imported yet.")
            fill_table(self.table, [])
            return
        s = self.store.stats(dataset_id)
        self.summary.setText(f"Total images: {s['total_images']} · annotated/processed: {s['processed_images']} · "
                             f"unannotated: {s['remaining_images']} · failed: {s['failed_images']} · "
                             f"pending review: {s['pending']} · approved: {s['approved']}")
        status = None if self.status.currentIndex() == 0 else self.status.currentText()
        images = self.store.images(dataset_id, status=status, brand_id=self.brand.currentData())
        text = self.search.text().strip().lower()
        if text:
            images = [i for i in images if text in os.path.basename(i["path"]).lower()]
        counts = {}
        for a in self.store.annotations(dataset_id=dataset_id):
            counts[a["image_id"]] = counts.get(a["image_id"], 0) + (a["status"] != "rejected")
        fill_table(self.table, [[os.path.basename(i["path"]), i["folder"], i["status"], counts.get(i["id"], 0),
                                 f"{i['width']}×{i['height']}", i["error"]] for i in images],
                   keys=[i["id"] for i in images])

    @staticmethod
    def import_folder(parent, store, folder, on_done):
        progress = QProgressBar()
        progress.setWindowTitle("Importing dataset…")
        progress.resize(400, 30)
        progress.show()
        bridge = Bridge()
        bridge.progress.connect(lambda c, t, m: (progress.setRange(0, t), progress.setValue(c)))

        def work():
            return store.import_dataset(folder, progress=bridge.progress.emit)

        def done(result):
            progress.close()
            store.start_run("import", result["dataset_id"], output=folder)
            QMessageBox.information(parent, "Import complete",
                                    f"Images added: {result['images_added']} (of {result['total_images']})\n"
                                    f"Existing labels imported as unreviewed: {result['labels_imported']}\n\n"
                                    "Brand folders were added to Master Brands with permanent Brand IDs.")
            on_done()
        run_in_thread(work, done, lambda msg: (progress.close(), QMessageBox.critical(parent, "Import", msg)),
                      bridge=bridge)

    def _import(self):
        folder = QFileDialog.getExistingDirectory(self, "Select dataset folder (contains brand folders)")
        if folder:
            self.import_folder(self, self.store, folder, lambda: (self.refresh(), self.changed.emit()))

    def _rescan(self):
        d = self.store.dataset(self.dataset.currentData()) if self.dataset.currentData() else None
        if d:
            self.import_folder(self, self.store, d["root"], lambda: (self.refresh(), self.changed.emit()))

    def _reimport(self):
        dataset_id = self.dataset.currentData()
        if dataset_id:
            r = self.store.reimport_labels(dataset_id)
            QMessageBox.information(self, "Re-import labels", f"Replaced {r['removed_pending']} unreviewed "
                                    f"imported box(es); imported {r['imported']} from the label files. "
                                    "Reviewed, manual and AI annotations were not changed.")
            self.refresh_images()
            self.changed.emit()

    def _remove(self):
        d = self.store.dataset(self.dataset.currentData()) if self.dataset.currentData() else None
        if d and QMessageBox.question(self, "Remove dataset",
                                      f"Remove '{d['name']}' and its annotations from the app's database?\n\n"
                                      "Files on disk are NOT touched.", QMessageBox.Yes | QMessageBox.No,
                                      QMessageBox.No) == QMessageBox.Yes:
            self.store.remove_dataset(d["id"])
            self.refresh()
            self.changed.emit()

    def _validate(self):
        d = self.store.dataset(self.dataset.currentData()) if self.dataset.currentData() else None
        if not d:
            return
        classes = Path(d["root"]) / "classes.txt"
        n = len([l for l in classes.read_text(encoding="utf-8").splitlines() if l.strip()]) if classes.is_file() else None
        report = validate_folder(d["root"], n)
        lines = [f"Label validation for {d['root']}" + (f" ({n} classes in classes.txt)" if n else
                                                         " (no classes.txt: class IDs not range-checked)")]
        for key, value in report["summary"].items():
            lines.append(f"  {key.replace('_', ' ')}: {value}")
        for key in ("bad_class_ids", "bad_bbox", "bad_polygon", "malformed_lines", "orphan_labels"):
            for item in report[key][:30]:
                lines.append(f"  [{key}] {item}")
        lines.append("Empty labels are valid 'nothing here' examples and are reported only.")
        self.report.setPlainText("\n".join(lines))

    def _duplicates(self):
        groups = find_duplicates(self.store.images(self.dataset.currentData()))
        text = [f"{len(groups)} group(s) of identical images (by content):"]
        for g in groups:
            text.append("  • " + "\n    ".join(g))
        self.report.setPlainText("\n".join(text))

    def _open(self):
        keys = selected_keys(self.table)
        if keys:
            self.open_image.emit(keys[0])

    def _history(self):
        keys = selected_keys(self.table)
        if not keys:
            return
        rows = self.store.history(keys[0])
        fill_table(self.hist, [[h["at"], h["action"], h["annotation_id"], h["detail"][:200]] for h in rows])


# ================================================================ Master brands
class BrandDialog(QDialog):
    def __init__(self, parent, brand=None):
        super().__init__(parent)
        self.setWindowTitle("Edit brand" if brand else "Add brand")
        form = QFormLayout(self)
        self.name = QLineEdit(brand["name"] if brand else "")
        self.aliases = QLineEdit("|".join(brand["aliases"]) if brand else "")
        self.aliases.setPlaceholderText("Alternative names separated by |  e.g. Coke|Coca Cola")
        self.category = QLineEdit(brand["category"] if brand else "")
        self.category.setPlaceholderText("e.g. Soft drink, Beer, Water, Energy drink")
        self.active = QCheckBox("Active")
        self.active.setChecked(brand["active"] if brand else True)
        if brand:
            form.addRow("Brand ID:", QLabel(brand["code"] + "  (permanent, never reused)"))
        form.addRow("Brand name:", self.name)
        form.addRow("Alternative names:", self.aliases)
        form.addRow("Category:", self.category)
        form.addRow("", self.active)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self):
        return (self.name.text().strip(), [a for a in self.aliases.text().split("|") if a.strip()],
                self.category.text().strip(), self.active.isChecked())


class BrandsPage(QWidget):
    changed = pyqtSignal()

    def __init__(self, store):
        super().__init__()
        self.store = store
        lay = QVBoxLayout(self)
        lay.addWidget(title("Master Brands", "Brand IDs are permanent and never reused, so a brand keeps its "
                            "ID on every bottle, can, carton and dataset. Logo reference images are used for "
                            "symbol detection until a logo model is trained."))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search name, alias, category or ID…")
        self.search.textChanged.connect(self.refresh)
        lay.addWidget(row(self.search, button("➕ Add", self._add, "primary"), button("✏ Edit", self._edit),
                          button("Deactivate", self._deactivate), button("🗑 Delete", self._delete, "danger"),
                          button("🖼 Add logo reference…", self._add_logo),
                          button("Import CSV/Excel…", self._import), button("Export CSV…", self._export)))
        self.table = make_table(["Brand ID", "Name", "Alternative names", "Category", "Active", "Logo refs",
                                 "Annotations"])
        self.table.doubleClicked.connect(self._edit)
        lay.addWidget(self.table, 1)

    def refresh(self):
        counts = {}
        for a in self.store.annotations():
            if a["brand_id"] and a["status"] != "rejected":
                counts[a["brand_id"]] = counts.get(a["brand_id"], 0) + 1
        brands = self.store.brands.search(self.search.text())
        fill_table(self.table, [[b["code"], b["name"], ", ".join(b["aliases"]), b["category"],
                                 "Yes" if b["active"] else "No", len(self.store.brands.logos(b["id"])),
                                 counts.get(b["id"], 0)] for b in brands], keys=[b["id"] for b in brands])

    def _selected(self):
        keys = selected_keys(self.table)
        return self.store.brands.get(keys[0]) if keys else None

    def _add(self):
        dlg = BrandDialog(self)
        if dlg.exec_() == QDialog.Accepted:
            name, aliases, category, active = dlg.values()
            try:
                self.store.brands.add(name, aliases, category, active)
            except ValueError as exc:
                QMessageBox.warning(self, "Add brand", str(exc))
            self.refresh()
            self.changed.emit()

    def _edit(self):
        brand = self._selected()
        if not brand:
            return
        dlg = BrandDialog(self, brand)
        if dlg.exec_() == QDialog.Accepted:
            name, aliases, category, active = dlg.values()
            try:
                self.store.brands.update(brand["id"], name, aliases, category, active)
            except ValueError as exc:
                QMessageBox.warning(self, "Edit brand", str(exc))
            self.refresh()
            self.changed.emit()

    def _deactivate(self):
        brand = self._selected()
        if brand and QMessageBox.question(self, "Deactivate", f"Deactivate {brand['code']} {brand['name']}? "
                                          "It keeps its ID and annotations but is no longer matched by AI.",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.store.brands.deactivate(brand["id"])
            self.refresh()
            self.changed.emit()

    def _delete(self):
        brand = self._selected()
        if not brand:
            return
        if QMessageBox.question(self, "Delete", f"Delete {brand['code']} {brand['name']}? Its ID will never be "
                                "reused.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            self.store.brands.delete(brand["id"])
        except ValueError as exc:
            QMessageBox.warning(self, "Delete", str(exc))
        self.refresh()
        self.changed.emit()

    def _add_logo(self):
        brand = self._selected()
        if not brand:
            QMessageBox.information(self, "Logo reference", "Select a brand first.")
            return
        files, _ = QFileDialog.getOpenFileNames(self, f"Logo images for {brand['name']}", "",
                                                "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        for f in files:
            self.store.brands.add_logo(brand["id"], f, workspace_dir() / "logos")
        self.refresh()

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import brands", "", "CSV or Excel (*.csv *.xlsx)")
        if path:
            try:
                r = self.store.brands.import_file(path)
                QMessageBox.information(self, "Import", f"Added {r['added']}, updated {r['updated']}, "
                                        f"skipped {r['skipped']} (existing IDs kept).")
            except Exception as exc:
                QMessageBox.critical(self, "Import", str(exc))
            self.refresh()
            self.changed.emit()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export brands", "master_brands.csv", "CSV (*.csv)")
        if path:
            self.store.brands.export_csv(path)
            QMessageBox.information(self, "Export", f"Saved {path}")
