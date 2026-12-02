# BevIQ Brand Annotator
**Beverage Intelligence, Simplified.** Automatic and manual annotation of beverage brand images:
brand name, brand symbol/logo, packaging type and volume, as bounding boxes or polygons.

## Start

```powershell
cd "C:\Users\ANUVAB MOHANTY\Downloads\annotation"
.venv\Scripts\python.exe main.py            # BevIQ (full application)
.venv\Scripts\python.exe annotation_core.py # Grid Tool on its own (also a page inside BevIQ)
```

New computer: `py -m venv .venv` then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
On first use EasyOCR downloads its text models (~100 MB); SAM (~40 MB) is downloaded from
Model Configuration.

## Typical workflow

1. **Dataset Management → Import dataset folder** (one sub-folder per brand). Images are read in
   place, never modified. Brand folders become Master Brands with permanent IDs. Existing YOLO
   labels are imported as *unreviewed* ("unspecified" category).
2. **Master Brands**: add brands, alternative names (Coke|Coca Cola), categories, and logo
   reference images; import/export CSV or Excel.
3. **Auto Annotation**: choose dataset, mode (Name + Symbol / Only Name / Only Symbol / Packaging /
   All), options, output folder → **START**. Pause, Resume, Cancel; live progress and log. A JSON +
   CSV report is written per run.
4. **Review Annotations**: filter (pending, low confidence, unknown brands, source…), approve,
   reject, assign a brand (or create a new one), edit in the editor, re-run AI, save a box as a logo
   reference.
5. **Manual / Name / Symbol / Name + Symbol / Packaging Annotation**: the editor (see keys below).
6. **Export**: YOLO detection, YOLO segmentation, JSON, CSV, with a train/val dataset folder.
7. **Model Configuration → Train** a logo or packaging model on approved annotations, **Validate**
   it, and **Evaluate** AI against reviewed ground truth.

## Editor keys
Click the image first. **B** box · **P** polygon (click points, double-click/Enter to finish,
Backspace = remove last, Esc = cancel) · **V** select/move/resize · double-click a polygon edge =
add point · right-click a point = delete it · **Delete** delete shape · mouse wheel = zoom · **F** fit ·
**A / D** previous / next image (auto-saves) · **Ctrl+S** save · **Ctrl+Z / Ctrl+Y** undo / redo.

Colours: blue = brand name, red = symbol, green = packaging, purple = imported. Dashed = pending,
solid = approved, dotted grey = rejected.

## What each AI step really uses (shown live on the Model Configuration page)

| Step | Model | Needs |
|---|---|---|
| Brand name (Mode 2) | EasyOCR + fuzzy matching against Master Brands & aliases | nothing |
| Volume (ml / cl / L / oz) | OCR text, validated to 50–5000 ml | nothing |
| Packaging | `models/yolo11n.pt` (pretrained: bottle, cup→can) | train for cartons/boxes |
| Symbol / logo (Mode 3) | trained logo model **if configured**; otherwise search for the brand's logo reference images (brand only assigned when clear; always pending) | logo references or a trained model |
| Polygons | MobileSAM box prompts → polygons, editable | download in Model Configuration |

No predictions are invented: a model is only used when its weights exist. Unknown logos are left as
**Unknown brand** for review; they are never forced onto an existing brand.

## Data safety
- Original images and label files are never changed by BevIQ; exports go to separate folders.
- AI results are *pending*. Manual, edited and approved annotations are **locked**: later AI runs
  never overwrite them. Editing an AI prediction keeps the original as *rejected* (for honest
  evaluation) and stores the correction as manual ground truth.
- Database, backups, undo manifests, exports and training runs live in `workspace/`.
- Grid Tool / pipeline changes are backed up; **Restore from Backup** undoes them.

## Evaluation
Ground truth = human-approved annotations on fully reviewed images (folder names are never used as
ground truth). Reported: precision, recall, F1, AP50/mAP50, IoU (detection); accuracy, per-brand
precision/recall, confusion matrix (classification); CER, WER, brand identification rate (OCR);
mask IoU, Dice (segmentation). Training validation reports precision, recall, mAP50, mAP50-95.

## Files

| Path | Purpose |
|---|---|
| `main.py` | BevIQ application |
| `beviq/data/` | SQLite: brands, datasets, images, annotations, history, runs; validation |
| `beviq/ai/` | model registry, OCR + brand matching + volume, packaging, logos, SAM, pipeline + bulk engine |
| `beviq/export.py`, `evaluation.py`, `training.py` | exports, metrics, training/validation |
| `beviq/ui/` | main window, editor, all pages |
| `beviq/core/` | file safety (backups, restore), dataset tools, settings |
| `annotation_core.py`, `Annotation.py` | Grid Tool (Annotate for All) and pipeline dialog |
| `auto_annotate.py` | command-line OCR annotator |
| `tests/` | `.venv\Scripts\python.exe -m pytest -q tests` |

## Limits (honest)
- CPU only on this computer: OCR takes ~10–45 s per photo; bulk runs of large datasets take hours.
- Logo detection without a trained model is approximate (reference search); train a logo model on
  ~100+ approved boxes per brand for reliable symbol detection.
- The pretrained packaging model knows bottles and cups only; cartons/boxes need a trained model.
