import sys
import os
import cv2
import glob
import shutil
import csv
from pathlib import Path
from ultralytics import YOLO

from annotation_core import (
    AnnotationWidget,
    ImagePreviewDialog,
    SafeDatasetToolsMixin,
    detection_to_yolo_line,
    filter_detections,
    read_class_names,
)
from beviq.core import safety
from beviq.core import settings as beviq_settings

# PyQt5 UI Framework
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QDialog, QVBoxLayout, QHBoxLayout,
    QGridLayout, QScrollArea, QPushButton, QLabel, QComboBox, QStatusBar,
    QMessageBox, QLineEdit, QFileDialog, QGroupBox, QRadioButton, QTextEdit,
    QCompleter, QCheckBox
)
from PyQt5.QtCore import Qt, QSize, pyqtSignal, QRect, QPoint
from PyQt5.QtGui import QPainter, QColor, QPixmap, QFont, QPen, QKeySequence, QImageReader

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

        path_layout.addWidget(QLabel("Auto-Annotation YOLO Model (.pt):"), 3, 0)
        self.auto_model_entry = QLineEdit()
        self.auto_model_entry.setPlaceholderText("Select a trained name/symbol YOLO model")
        path_layout.addWidget(self.auto_model_entry, 3, 1)
        btn_auto_model = QPushButton("Browse")
        btn_auto_model.clicked.connect(lambda: self.browse_model(self.auto_model_entry))
        path_layout.addWidget(btn_auto_model, 3, 2)
        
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
        auto_layout.addWidget(QLabel("Annotation mode:"), 0, 0)
        self.auto_mode_combo = QComboBox()
        self.auto_mode_combo.addItems(["Name + Symbol", "Name only", "Symbol only"])
        auto_layout.addWidget(self.auto_mode_combo, 0, 1)

        auto_layout.addWidget(QLabel("Confidence (0.05-0.99):"), 0, 2)
        self.auto_confidence_entry = QLineEdit("0.35")
        auto_layout.addWidget(self.auto_confidence_entry, 0, 3)

        self.auto_overwrite_checkbox = QCheckBox("Overwrite existing .txt labels (backed up first)")
        self.auto_overwrite_checkbox.setChecked(False)
        auto_layout.addWidget(self.auto_overwrite_checkbox, 1, 0, 1, 2)
        auto_layout.addWidget(QLabel("Name/symbol modes require model classes containing name/text or symbol/logo."), 1, 2, 1, 2)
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

        btn_rename = QPushButton("2. Rename (preview first)")
        btn_rename.clicked.connect(self.run_rename)
        action_grid.addWidget(btn_rename, 0, 1)

        btn_sync = QPushButton("3. Correct Class IDs (preview first)")
        btn_sync.clicked.connect(self.run_class_sync)
        action_grid.addWidget(btn_sync, 1, 0)

        btn_crop = QPushButton("4. Cropping")
        btn_crop.clicked.connect(self.run_yolo_cropping)
        action_grid.addWidget(btn_crop, 1, 1)

        self.btn_transfer = QPushButton("5. Move/Copy Folders")
        self.btn_transfer.clicked.connect(self.run_folder_transfer)
        action_grid.addWidget(self.btn_transfer, 2, 0, 1, 2)

        btn_auto = QPushButton("6. Auto Annotate All Brand Folders")
        btn_auto.setStyleSheet("background-color: #1976D2; color: white; font-weight: bold;")
        btn_auto.clicked.connect(self.run_auto_annotation)
        action_grid.addWidget(btn_auto, 3, 0, 1, 2)

        btn_restore = QPushButton("↩ Restore from Backup (undo an operation)")
        btn_restore.clicked.connect(self.restore_from_backup)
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

    def browse_model(self, target_entry):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model", "", "YOLO Models (*.pt);;All Files (*)"
        )
        if path:
            target_entry.setText(os.path.normpath(path))

    def log(self, message):
        self.log_text.append(message)
        QApplication.processEvents()

    # CORE LOGIC CONVERTED DIRECTLY FROM TKINTER METHODS
    def run_yolo_cropping(self):
        src = self.src_entry.text().strip()
        dest = self.dest_entry.text().strip()

        if not os.path.exists(self.detected_model):
            QMessageBox.critical(self, "Error", f"Model file '{self.detected_model}' not found in the script folder!")
            return
        if not src or not dest:
            QMessageBox.critical(self, "Error", "Source and Destination paths are required!")
            return
        try:
            user_limit = int(self.crop_limit_entry.text().strip())
        except ValueError:
            user_limit = 0

        self.log(f"▶ Initializing local YOLOv8 engine: {self.detected_model}...")
        try:
            model = YOLO(self.detected_model)
            input_root, output_root = Path(src), Path(dest)
            brand_dirs = [d for d in input_root.iterdir() if d.is_dir()]
            image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff')
            
            for brand_dir in brand_dirs:
                brand_name = brand_dir.name
                image_paths = [p for p in brand_dir.iterdir() if p.suffix.lower() in image_extensions]
                if not image_paths:
                    continue
                
                total_found = len(image_paths)
                if user_limit > 0 and total_found > user_limit:
                    image_paths = image_paths[:user_limit]
                    self.log(f"📂 Brand '{brand_name}': Limit set to {user_limit} (Found {total_found}).")
                else:
                    self.log(f"📂 Brand '{brand_name}': Limit is 'All' (Found {total_found}).")

                dest_brand_dir = output_root / brand_name
                dest_brand_dir.mkdir(parents=True, exist_ok=True)
                
                for img_path in image_paths:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    results = model.predict(source=img, conf=0.35, verbose=False)
                    result = results[0]
                    if result.boxes is None or len(result.boxes) == 0:
                        continue
                        
                    for i, box in enumerate(result.boxes):
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        class_id = int(box.cls[0].item())
                        class_name = model.names[class_id]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
                        
                        cropped_img = img[y1:y2, x1:x2]
                        if cropped_img.size == 0:
                            continue
                        crop_filename = f"{img_path.stem}_crop_{class_name}_{i}.png"
                        cv2.imwrite(str(dest_brand_dir / crop_filename), cropped_img)
                        
            self.log("✅ Custom limit cropping phase ended!")
            QMessageBox.information(self, "Success", "Batch Cropping operation complete!")
        except Exception as e:
            self.log(f"❌ Error during YOLO processing: {str(e)}")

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

        root_classes_path = src / "classes.txt"
        if root_classes_path.exists():
            class_map = read_class_names(root_classes_path)
        else:
            class_map = read_class_names(sorted(
                folder.name for folder in src.iterdir() if folder.is_dir()
            ))
            self.log("⚠️ Root classes.txt not found; using sorted brand-folder order for class IDs.")

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
        brand_dirs = sorted(folder for folder in src.iterdir() if folder.is_dir())
        if not brand_dirs:
            QMessageBox.warning(self, "No Brand Folders", "The input folder has no brand subfolders.")
            return

        self.log(f"▶ Starting auto-annotation: {mode_label}, confidence={confidence:.2f}")
        self.log(f"Loading custom YOLO model: {model_path}")
        report_rows = []
        counters = {"annotated": 0, "existing": 0, "no_detection": 0, "unreadable": 0, "missing_class": 0, "failed": 0}
        try:
            model = YOLO(str(model_path))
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
                        image = cv2.imread(str(image_path))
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

# AnnotationWidget and ImagePreviewDialog are shared with annotation_core.py.


class AnnotationTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Annotation Tool - Grid View")
        self.image_dir = ""
        self.image_paths = []
        self.annotation_widgets = []
        self.loading_session_id = 0
        self.current_brand_index = -1
        self.brand_folders = []
        
        self.resize(1400, 900)
        self.setup_ui()
    
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.setSpacing(5)
        
        toolbar = self.create_toolbar()
        main_layout.addLayout(toolbar)
        
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.grid_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(5)
        self.grid_layout.setContentsMargins(2, 2, 2, 2)
        self.grid_scroll.setWidget(self.grid_widget)
        main_layout.addWidget(self.grid_scroll, 1)
        
        self.nav_toolbar = QHBoxLayout()
        self.setup_navigation_toolbar()
        main_layout.addLayout(self.nav_toolbar)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")
        
    def create_toolbar(self):
        toolbar = QHBoxLayout()
        
        # --- MERGED UTILITY CONTROL BUTTON ---
        self.open_pipeline_btn = QPushButton("🚀 Open Dataset Automation Pipeline")
        self.open_pipeline_btn.setStyleSheet("background-color: #2c3e50; color: white; font-weight: bold; padding: 4px;")
        self.open_pipeline_btn.clicked.connect(self.open_pipeline_dialog)
        toolbar.addWidget(self.open_pipeline_btn)
        
        self.open_brand_btn = QPushButton("📁 Open Brand Folder")
        self.open_brand_btn.clicked.connect(self.open_brand_directory)
        toolbar.addWidget(self.open_brand_btn)
        
        self.open_main_btn = QPushButton("📂 Open Main Folder (Multi-Brand)")
        self.open_main_btn.clicked.connect(self.open_main_directory)
        toolbar.addWidget(self.open_main_btn)
        
        self.save_btn = QPushButton("💾 Save All")
        self.save_btn.clicked.connect(self.save_all_annotations)
        toolbar.addWidget(self.save_btn)
        
        self.clear_btn = QPushButton("🗑️ Clear All")
        self.clear_btn.clicked.connect(self.clear_all_annotations)
        toolbar.addWidget(self.clear_btn)
        
        self.select_all_btn = QPushButton("✅ Select All")
        self.select_all_btn.clicked.connect(self.select_all_images)
        self.select_all_btn.setShortcut(QKeySequence.SelectAll)
        toolbar.addWidget(self.select_all_btn)

        self.deselect_all_btn = QPushButton("🔲 Deselect All")
        self.deselect_all_btn.clicked.connect(self.deselect_all_images)
        toolbar.addWidget(self.deselect_all_btn)
        
        toolbar.addWidget(QLabel("Grid:"))
        self.grid_combo = QComboBox()
        self.grid_combo.addItems(["3x3", "4x4", "5x5", "6x6", "7x7", "8x8", "9x9", "10x10"])
        self.grid_combo.setCurrentText("6x6")
        self.grid_combo.currentTextChanged.connect(self.update_grid)
        toolbar.addWidget(self.grid_combo)
        
        self.brand_label = QLabel("Class: Brands")
        toolbar.addWidget(self.brand_label)
        self.brand_combo = QComboBox()
        self.brand_combo.setEditable(True)
        self.brand_combo.setInsertPolicy(QComboBox.NoInsert)
        self.brand_combo.completer().setCompletionMode(QCompleter.PopupCompletion)
        self.brand_combo.completer().setCaseSensitivity(Qt.CaseInsensitive)
        self.brand_combo.setMinimumWidth(250)
        self.brand_combo.currentIndexChanged.connect(self.on_brand_combo_changed)
        toolbar.addWidget(self.brand_combo)
        
        self.brand_label.hide()
        self.brand_combo.hide()
        toolbar.addStretch()
        
        self.image_count_label = QLabel("Images: 0")
        toolbar.addWidget(self.image_count_label)
        
        self.delete_labels_btn = QPushButton("❌ Delete Labels (Del)")
        self.delete_labels_btn.clicked.connect(self.delete_selected_labels)
        self.delete_labels_btn.setShortcut(QKeySequence.Delete)
        toolbar.addWidget(self.delete_labels_btn)

        self.delete_small_labels_btn = QPushButton("🧹 Delete Labels (≤9KB)")
        self.delete_small_labels_btn.clicked.connect(self.delete_labels_small_images)
        toolbar.addWidget(self.delete_small_labels_btn)

        return toolbar

    def open_pipeline_dialog(self):
        """Displays the execution dashboard view natively inside the main PyQt thread."""
        dialog = PipelineControlDialog(self)
        dialog.exec_()
    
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
        dir_path = QFileDialog.getExistingDirectory(self, "Select Brand Folder")
        if dir_path:
            self.hide_navigation_toolbar()
            self.brand_label.hide()
            self.brand_combo.hide()
            self.image_dir = dir_path
            self.load_images()
            self.status_bar.showMessage(f"Loaded brand folder: {os.path.basename(dir_path)}")
    
    def open_main_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Main Folder (contains brand folders)")
        if dir_path:
            self.brand_folders = []
            for item in os.listdir(dir_path):
                item_path = os.path.join(dir_path, item)
                if os.path.isdir(item_path): self.brand_folders.append(item_path)
            
            if self.brand_folders:
                self.brand_folders.sort()
                self.show_navigation_toolbar()
                self.brand_label.show()
                self.brand_combo.show()
                
                brand_names = [os.path.basename(b) for b in self.brand_folders]
                self.brand_combo.blockSignals(True)
                self.brand_combo.clear()
                self.brand_combo.addItems(brand_names)
                self.brand_combo.blockSignals(False)
                self.current_brand_index = 0
                self.load_current_brand()               
            else:
                QMessageBox.warning(self, "No Brand Folders", "The selected folder doesn't contain any subdirectories.")
    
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
        
        for i, img_path in enumerate(page_images):
            if self.loading_session_id != current_session: return
            widget = AnnotationWidget(img_path, target_size=widget_size, parent=self)
            widget.annotationChanged.connect(self.on_widget_selected)
            self.annotation_widgets.append(widget)
            
            row, col = i // cols, i % cols
            self.grid_layout.addWidget(widget, row, col)
            
            if i % 5 == 0:
                QApplication.processEvents()
                self.image_count_label.setText(f"{i + 1} / {len(self.image_paths)}")

        self.grid_widget.update()
        self.image_count_label.setText(f"{len(self.image_paths)} / {len(self.image_paths)}")

    def load_images(self):
        self.status_bar.showMessage("Loading images...")
        QApplication.processEvents()
        for widget in self.annotation_widgets: widget.deleteLater()
        self.annotation_widgets.clear()

        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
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
            try:
                if safety.safe_remove_label(txt_path):
                    deleted_count += 1
            except OSError as e: print(f"Error deleting {txt_path}: {e}")
            widget.update()
        self.status_bar.showMessage(f"Deleted {deleted_count} annotation files.")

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
            self.status_bar.showMessage("All annotations cleared")
    
    def closeEvent(self, event):
        self.save_all_annotations()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnnotationTool()
    window.show()
    sys.exit(app.exec_())
