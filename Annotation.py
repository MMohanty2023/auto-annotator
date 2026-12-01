import sys
import os
import cv2
import glob
import shutil
import csv
from pathlib import Path
from ultralytics import YOLO

from annotation_core import (
    detection_to_yolo_line,
    filter_detections,
    read_class_names,
)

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
class PipelineControlDialog(QDialog):
    """
    Houses the automated pipeline operations converted to native PyQt5 layout
    to avoid running broken cross-framework event loops.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Account360 AI Dataset Pipeline Control 🚀")
        self.resize(750, 750)
        self.detected_model = "shape_detection_model_v8_30042026.pt"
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
        self.radio_move.setChecked(True)
        self.radio_copy = QRadioButton("Copy Folders (Duplicate)")
        trans_vbox.addWidget(self.radio_move)
        trans_vbox.addWidget(self.radio_copy)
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

        self.auto_overwrite_checkbox = QCheckBox("Overwrite existing .txt labels")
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
        
        btn_clean = QPushButton("1. Delete Bad Images")
        btn_clean.clicked.connect(self.run_cleanup)
        action_grid.addWidget(btn_clean, 0, 0)

        btn_rename = QPushButton("2. Rename")
        btn_rename.clicked.connect(self.run_rename)
        action_grid.addWidget(btn_rename, 0, 1)

        btn_sync = QPushButton("3. Correct Class IDs")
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
    def run_cleanup(self):
        src = self.src_entry.text().strip()
        if not src:
            QMessageBox.critical(self, "Error", "Please pick an Input Folder first!")
            return
        self.log("▶ Starting Dataset Cleanup Operations...")
        try:
            total_deleted = 0
            image_exts = {'.jpg', '.jpeg', '.png'}
            allowed_exts = {'.jpg', '.jpeg', '.png', '.txt'}

            for folder in os.listdir(src):
                sub_dir = os.path.join(src, folder)
                if not os.path.isdir(sub_dir) or "classes.txt" in folder:
                    continue

                all_files = os.listdir(sub_dir)
                for file in all_files:
                    file_path = os.path.join(sub_dir, file)
                    if not os.path.isfile(file_path):
                        continue
                    ext = Path(file).suffix.lower()

                    if ext not in allowed_exts:
                        if file != "classes.txt":
                            os.remove(file_path)
                            self.log(f"🗑️ Removed unsupported extension file: {file}")
                            total_deleted += 1
                            continue

                    if ext == '.txt' and file != "classes.txt":
                        if os.path.getsize(file_path) == 0:
                            os.remove(file_path)
                            self.log(f"🗑️ Removed 0KB text label: {file}")
                            total_deleted += 1
                            stem = Path(file).stem
                            for img_ext in image_exts:
                                potential_img = os.path.join(sub_dir, f"{stem}{img_ext}")
                                if os.path.exists(potential_img):
                                    os.remove(potential_img)
                                    self.log(f"🗑️ Removed parent image of 0KB text file: {Path(potential_img).name}")
                                    total_deleted += 1
                            continue

                remaining_files = os.listdir(sub_dir)
                for file in remaining_files:
                    file_path = os.path.join(sub_dir, file)
                    if not os.path.isfile(file_path):
                        continue
                    ext = Path(file).suffix.lower()
                    if ext in image_exts:
                        stem = Path(file).stem
                        matching_txt = os.path.join(sub_dir, f"{stem}.txt")
                        has_labels_present = any(f.endswith('.txt') and f != "classes.txt" for f in remaining_files)
                        if has_labels_present and not os.path.exists(matching_txt):
                            os.remove(file_path)
                            self.log(f"🗑️ Removed image lacking coordinate labels: {file}")
                            total_deleted += 1

            self.log(f"✅ Cleanup finished. Cleaned up {total_deleted} invalid/corrupted files.")
            QMessageBox.information(self, "Success", f"Cleanup completed! Removed {total_deleted} files.")
        except Exception as e:
            self.log(f"❌ Error during cleanup: {str(e)}")

    def run_rename(self):
        src = self.src_entry.text().strip()
        if not src:
            QMessageBox.critical(self, "Error", "Please pick an Input Folder first!")
            return
        self.log("▶ Starting File Renaming Stage...")
        try:
            image_extensions = {'.jpg', '.jpeg', '.png'}
            for folder in os.listdir(src):
                sub_dir = os.path.join(src, folder)
                if not os.path.isdir(sub_dir) or "classes.txt" in folder:
                    continue
                self.log(f"Processing directory: {folder}")
                all_items = os.listdir(sub_dir)
                images = [f for f in all_items if Path(f).suffix.lower() in image_extensions]
                txts = {Path(f).stem: f for f in all_items if Path(f).suffix.lower() == '.txt' and f != "classes.txt"}
                temp_renamed = []

                for count, img_file in enumerate(images):
                    img_path = os.path.join(sub_dir, img_file)
                    img_stem = Path(img_file).stem
                    temp_img_name = f"temp_{folder}_file_{count}{Path(img_file).suffix}"
                    temp_img_path = os.path.join(sub_dir, temp_img_name)
                    
                    temp_txt_path = None
                    txt_path = None
                    if img_stem in txts:
                        txt_file = txts[img_stem]
                        txt_path = os.path.join(sub_dir, txt_file)
                        temp_txt_name = f"temp_{folder}_file_{count}.txt"
                        temp_txt_path = os.path.join(sub_dir, temp_txt_name)
                    
                    os.rename(img_path, temp_img_path)
                    if txt_path and temp_txt_path:
                        os.rename(txt_path, temp_txt_path)
                    temp_renamed.append((temp_img_path, temp_txt_path, count))

                for temp_img, temp_txt, idx in temp_renamed:
                    final_img = os.path.join(sub_dir, f"{folder}_{idx}.jpg")
                    os.rename(temp_img, final_img)
                    if temp_txt:
                        final_txt = os.path.join(sub_dir, f"{folder}_{idx}.txt")
                        os.rename(temp_txt, final_txt)

            self.log("✅ Dataset files renamed safely.")
            QMessageBox.information(self, "Success", "File renaming completed successfully!")
        except Exception as e:
            self.log(f"❌ Error during Rename step: {str(e)}")

    def run_class_sync(self):
        src = self.src_entry.text().strip()
        ref_class_file = self.class_entry.text().strip()
        if not src or not ref_class_file or not os.path.exists(ref_class_file):
            QMessageBox.critical(self, "Error", "Input path or Reference classes.txt file is missing!")
            return
        self.log("▶ Syncing Class Labels...")
        try:
            with open(ref_class_file, "r") as f:
                class_name_list = f.read().strip().split("\n")
            all_dirs = [d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d))]
            unmatched = []

            for dir_name in all_dirs:
                if dir_name not in class_name_list:
                    unmatched.append(dir_name)
                    continue
                dir_path = os.path.join(src, dir_name)
                dst_classes_path = os.path.join(dir_path, "classes.txt")
                if os.path.exists(dst_classes_path):
                    os.remove(dst_classes_path)
                shutil.copy(ref_class_file, dst_classes_path)
                new_id = class_name_list.index(dir_name)
                
                for filepath in glob.iglob(os.path.join(dir_path, '*.txt')):
                    if filepath.lower().endswith("classes.txt"):
                        continue
                    with open(filepath, 'r') as file:
                        lines = file.readlines()
                    modified = False
                    updated_lines = []
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            parts[0] = str(new_id)
                            modified = True
                        updated_lines.append(" ".join(parts) + "\n")
                    if modified:
                        with open(filepath, 'w') as file:
                            file.writelines(updated_lines)

            if unmatched:
                unmatched_path = os.path.join(src, "unmatched_folders.txt")
                with open(unmatched_path, "w") as uf:
                    uf.write("\n".join(unmatched))
                self.log(f"⚠️ Unmatched brand names saved to: {unmatched_path}")

            self.log(f"✅ Processed {len(all_dirs) - len(unmatched)} folders successfully.")
            QMessageBox.information(self, "Success", "Label sync complete!")
        except Exception as e:
            self.log(f"❌ Error during Label adjustment step: {str(e)}")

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
                        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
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

            report_path = src / "auto_annotation_report.csv"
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

    def run_folder_transfer(self):
        src = self.src_entry.text().strip()
        dest = self.dest_entry.text().strip()
        mode = "move" if self.radio_move.isChecked() else "copy"

        if not src or not dest:
            QMessageBox.critical(self, "Error", "Step 5 requires both Input (Source) and Output (Destination) paths!")
            return

        raw_text = self.brand_text_area.toPlainText().strip()
        if not raw_text:
            QMessageBox.critical(self, "Error", "Please paste or type at least one brand name in the Text box area!")
            return

        brands_to_process = [line.strip() for line in raw_text.split("\n") if line.strip()]
        self.log(f"▶ Starting requested folder operations [{mode.upper()} mode] for {len(brands_to_process)} brand names...")

        os.makedirs(dest, exist_ok=True)
        success_count = 0
        skip_count = 0

        for brand in brands_to_process:
            src_path = os.path.join(src, brand)
            dest_path = os.path.join(dest, brand)

            if os.path.exists(src_path) and os.path.isdir(src_path):
                try:
                    if os.path.exists(dest_path):
                        self.log(f"⚠️ Destination already has folder '{brand}', skipping to protect override conflict...")
                        skip_count += 1
                        continue

                    if mode == "move":
                        shutil.move(src_path, dest_path)
                        self.log(f"🚚 Moved folder successfully: '{brand}'")
                    else:
                        shutil.copytree(src_path, dest_path)
                        self.log(f"📋 Copied folder successfully: '{brand}'")
                    
                    success_count += 1
                except Exception as e:
                    self.log(f"❌ Error processing folder transfer for '{brand}': {str(e)}")
            else:
                self.log(f"🔎 Folder '{brand}' was not found in the selected Input directory path.")
                skip_count += 1

        self.log(f"✅ Transfer completed. Processed: {success_count} | Skipped/Not Found: {skip_count}")
        QMessageBox.information(self, "Success", f"Folder operation complete!\nProcessed: {success_count}\nSkipped: {skip_count}")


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
        self.setStyleSheet("border: 2px solid gray;")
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
        if not self.annotations:
            if os.path.exists(txt_path):
                try:
                    os.remove(txt_path)
                    self.is_dirty = False
                    return True
                except: return False
            return False
        try:
            with open(txt_path, 'w') as f:
                for ann in self.annotations:
                    x_center = ((ann['x1'] + ann['x2']) / 2) / self.image_width
                    y_center = ((ann['y1'] + ann['y2']) / 2) / self.image_height
                    width = (ann['x2'] - ann['x1']) / self.image_width
                    height = (ann['y2'] - ann['y1']) / self.image_height
                    f.write(f"{ann['class']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            self.is_dirty = False
            return True
        except Exception as e:
            print(f"Error saving: {e}")
            return False
    
    def paintEvent(self, event):
        painter = QPainter(self)
        if self.selected:
            painter.fillRect(self.rect(), QColor(200, 230, 255))
        else:
            painter.fillRect(self.rect(), QColor(240, 240, 240))
        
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
        painter.setPen(QColor(0, 0, 0))
        painter.setFont(QFont('Arial', 8))
        painter.drawText(5, 15, filename[:20] + ("..." if len(filename) > 20 else ""))
        
        if self.selected:
            painter.setPen(QPen(QColor(0, 100, 255), 3))
        else:
            painter.setPen(QPen(QColor(150, 150, 150), 1))
        painter.drawRect(0, 0, self.width() - 1, self.height() - 1)
    
    def draw_annotations(self, painter, offset_x, offset_y, scaled_width, scaled_height):
        for ann in self.annotations:
            scale_x = scaled_width / self.image_width
            scale_y = scaled_height / self.image_height
            x1 = ann['x1'] * scale_x + offset_x
            y1 = ann['y1'] * scale_y + offset_y
            x2 = ann['x2'] * scale_x + offset_x
            y2 = ann['y2'] * scale_y + offset_y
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
        self.btn_prev.setFocusPolicy(Qt.NoFocus) # Focus lock bypass karein
        self.btn_prev.clicked.connect(self.prev_image)
        button_layout.addWidget(self.btn_prev)
        
        self.btn_next = QPushButton("Next Image ▶ (D)")
        self.btn_next.setFocusPolicy(Qt.NoFocus) # Focus lock bypass karein
        self.btn_next.clicked.connect(self.next_image)
        button_layout.addWidget(self.btn_next)
        
        button_layout.addSpacing(15)
        self.btn_add = QPushButton("➕ Add Annotation (X)")
        self.btn_add.setFocusPolicy(Qt.NoFocus) # Focus lock bypass karein
        self.btn_add.clicked.connect(self.set_add_mode)
        button_layout.addWidget(self.btn_add)
        
        self.btn_crop = QPushButton("✂️ Crop Image (C)")
        self.btn_crop.setFocusPolicy(Qt.NoFocus) # Focus lock bypass karein
        self.btn_crop.clicked.connect(self.set_crop_mode)
        button_layout.addWidget(self.btn_crop)
        
        button_layout.addStretch()
        self.btn_save = QPushButton("💾 Save & Exit (S)")
        self.btn_save.setFocusPolicy(Qt.NoFocus) # Focus lock bypass karein
        self.btn_save.clicked.connect(self.save_and_close)
        self.btn_save.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 5px;")
        button_layout.addWidget(self.btn_save)
        
        self.btn_cancel = QPushButton("❌ Cancel (Esc)")
        self.btn_cancel.setFocusPolicy(Qt.NoFocus) # Focus lock bypass karein
        self.btn_cancel.clicked.connect(self.reject)
        button_layout.addWidget(self.btn_cancel)
        layout.addLayout(button_layout)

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
        
        self.load_image_context(self.current_index)

        # Main window par focus hold karein taaki keyPressEvent bypass na ho
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFocus()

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
        
        self.selected_idx = -1
        self.drawing = False
        self.current_rect = None
        self.active_handle = None
        self.mode = "MOVE"
        self.info_label.setText(f"Loaded: {os.path.basename(self.image_path)} | Mode: MOVE")
        
        self.btn_prev.setEnabled(self.current_index > 0)
        self.btn_next.setEnabled(self.current_index < len(self.widgets_list) - 1)
        self.update_display()

    def save_current_context_changes(self):
        if self.parent_widget:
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
                color = QColor(255, 165, 0) if self.mode == "CROP" else QColor(0, 255, 0)
                painter.setPen(QPen(color, 2))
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
        if event.key() == Qt.Key_S: 
            self.save_and_close()
            event.accept()
        elif event.key() == Qt.Key_D: 
            self.next_image()
            event.accept()
        elif event.key() == Qt.Key_A: 
            self.prev_image()
            event.accept()
        elif event.key() == Qt.Key_X: 
            self.set_add_mode()
            event.accept()
        elif event.key() == Qt.Key_C: 
            self.set_crop_mode()
            event.accept()
            
        # -------------------------------------------------------------------
        # INSTANT BOX DELETION WITHOUT SELECTION REQUIRED
        # -------------------------------------------------------------------
        elif event.key() in [Qt.Key_Delete, Qt.Key_Backspace]:
            # Agar kisi box ko click karke select kiya hai toh use choose karein,
            # warna automatic sabse latest/aakhri box ko target karein.
            target_idx = self.selected_idx
            if target_idx == -1 and len(self.annotations) > 0:
                target_idx = len(self.annotations) - 1
                
            if target_idx != -1:
                self.annotations.pop(target_idx)
                
                # Instant Sync logic background grid update ke liye
                if self.parent_widget:
                    self.parent_widget.annotations = [ann.copy() for ann in self.annotations]
                    self.parent_widget.is_dirty = True
                    self.parent_widget.update()
                
                self.selected_idx = -1
                self.update_display()
            event.accept()
            
        elif event.key() == Qt.Key_Escape: 
            self.reject()
            event.accept()
        else:
            super().keyPressEvent(event)

    def get_handle_at(self, label_pos):
        if self.selected_idx == -1: return None
        scale_x = self.scaled_width / self.image_width
        scale_y = self.scaled_height / self.image_height
        ann = self.annotations[self.selected_idx]
        x1, y1 = ann['x1'] * scale_x + self.offset_x, ann['y1'] * scale_y + self.offset_y
        x2, y2 = ann['x2'] * scale_x + self.offset_x, ann['y2'] * scale_y + self.offset_y
        
        pts = {"TL": (x1, y1), "TR": (x2, y1), "BL": (x1, y2), "BR": (x2, y2)}
        for name, (hx, hy) in pts.items():
            if QRect(int(hx-self.handle_size), int(hy-self.handle_size), self.handle_size*2, self.handle_size*2).contains(label_pos):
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
            self.save_current_context_changes()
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
            
            cropped = full_img.copy(x, y, w, h)
            if cropped.save(self.image_path, quality=95):
                txt_path = os.path.splitext(self.image_path)[0] + ".txt"
                if os.path.exists(txt_path):
                    try: os.remove(txt_path)
                    except: pass
                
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
        reply = QMessageBox.question(self, "Delete Labels", msg, QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if reply != QMessageBox.Yes: return

        deleted_count = 0
        for widget in selected_widgets:
            txt_path = os.path.splitext(widget.image_path)[0] + ".txt"
            widget.clear_annotations()
            widget.selected = False
            if os.path.exists(txt_path):
                try:
                    os.remove(txt_path)
                    deleted_count += 1
                except Exception as e: print(f"Error deleting {txt_path}: {e}")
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
                os.remove(txt_path)
                deleted_count += 1
                deleted_paths.add(img_path)
            except Exception as e:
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
        reply = QMessageBox.question(self, 'Clear All', 'Are you sure you want to clear ALL annotations?', QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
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
