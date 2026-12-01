# AI Brand Image Annotation & Model Accuracy Platform

This is a local-only Streamlit application for recursively scanning image datasets, mapping verified Excel/CSV Ground Truth, running a connected model or precomputed prediction file, reviewing annotations, calculating accuracy, and exporting timestamped reports.

## Run on Windows

Double-click `Start.bat`, or run:

```powershell
cd brand_accuracy_tool
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Recommended workflow

1. Dataset Upload: enter a local folder and scan recursively.
2. Excel/CSV Mapping: upload a verified Ground Truth sheet and confirm mappings.
3. Model Configuration: connect the real YOLO/ONNX/REST model or the supplied prediction CSV.
4. Accuracy Testing: run predictions and export the session reports.
5. Review the Dashboard, Image Review, analysis pages, and Testing History.

The supplied `all_model_predictions.csv` is a precomputed prediction file. Its `True_Bottle` column contains `images` for every row, so it is not a verified label column. The official accuracy denominator therefore remains zero until a verified Ground Truth sheet is mapped. Folder-derived label checks are only provisional audits.

Original PyQt annotation sources are kept in the project root and are wrapped by adapters; the Streamlit app never overwrites source images or source label files.

## AI Image Detection & Accuracy Testing

Sidebar page **AI Image Detection & Accuracy**:

UPLOAD IMAGE → AI DETECTION → BRAND PREDICTION → CONFIDENCE SCORE → GROUND TRUTH VERIFICATION → CORRECT/INCORRECT RESULT → ACCURACY REPORT

- **Model**: the configured YOLO model (`best.pt`) loads automatically. Inference matches the original `test.py` pipeline: `np.fromfile` + `cv2.imdecode`, `conf=0.50`, the model's own trained input size, and the best box per class. The model outputs brand name, class ID (Brand ID), confidence, top-3 and boxes. It does **not** output category, product name, logo/symbol labels or OCR text, so the UI shows those as "Not supported by model".
- **Inputs**: single or multiple files, drag & drop, a browser folder upload, or a local folder path (read in place). Supports JPG/JPEG/PNG/WEBP/BMP/TIFF. Batches can be 1/10/25/50/100/custom/all, first-N or random-N. A failed image never stops the batch.
- **Ground Truth priority**: (1) your confirmed verifications, keyed by image content hash, so re-uploading the same image is recognised; (2) previously verified manual annotations; (3) a verified Excel/CSV sheet, matched by exact path, filename or stem. `Brand__file.jpg` names or brand sub-folders only give *suggestions*, which stay **NEEDS MANUAL VERIFICATION** until you confirm them (one at a time or in bulk with an explicit confirmation).
- **Statuses**: CORRECT, INCORRECT, NEEDS MANUAL VERIFICATION, GROUND TRUTH MISSING, PREDICTION FAILED, MODEL NOT CONNECTED. An image is never CORRECT without verified Ground Truth. Individual image correctness is 100% / 0% / NOT EVALUATED.
- **Accuracy** = correct verified predictions / verified predictions × 100. Also reported: Top-1, Top-3, macro and weighted precision/recall/F1, brand-wise, category-wise, confusion matrix, Ground Truth coverage. Model confidence is shown separately and is never used as accuracy.
- **Storage**: SQLite tables `detection_runs`, `detection_results`, `verified_ground_truth` and `gt_audit_log` (append-only history of every create/confirm/correct/remove) in `database/brand_accuracy.db`. Uploaded images are saved byte-for-byte under `outputs/detection_uploads/`. Logs go to `logs/image_detection.log`.
- **Exports**: an Excel workbook (Image Results, Overall Accuracy, Brand-wise, Category-wise, Misclassified, Unverified, Low Confidence, Failed, Confusion Matrix, GT Audit History), the image-results CSV, and all reports as a CSV zip.

Note: `best_fixed.pt` in the model folder has a class-name table that does not match its weights (only 6 of the 110 dataset brands appear in it). Use `best.pt`.

Tests: `..\.venv\Scripts\python.exe -m pytest -q ..\tests`. `test_image_detection_real_model.py` runs the real `best.pt` on real dataset images.
