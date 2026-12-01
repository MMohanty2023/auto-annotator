# BevIQ Brand Annotator

Desktop tool for annotating beverage brand images (YOLO format).

## Run

```powershell
cd "C:\Users\ANUVAB MOHANTY\Downloads\annotation"
.venv\Scripts\python.exe annotation_core.py      # main app
.venv\Scripts\python.exe Annotation.py           # older app, same pipeline
```

First-time setup on a new machine:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then click **📂 Main Folder** and choose the folder that contains one sub-folder per brand.

## Files

| Path | Purpose |
|---|---|
| `annotation_core.py` | Main app: grid, box editor, Annotate for All, pipeline dialog |
| `Annotation.py` | Older app; shares the editor and pipeline with the main app |
| `auto_annotate.py` | OCR keyword annotator: `python auto_annotate.py <dataset> [--in-place]` |
| `beviq/` | Safety layer (backups, undo manifests, restore) and dataset operations |
| `models/yolo11n.pt` | Default cropping model (bottle / cup / wine glass) |
| `tests/` | Automated tests: `.venv\Scripts\python.exe -m pytest -q tests` |
| `validation_reports/` | Annotate-for-All reports and undo records (needed by **Undo Auto**) |
| `workspace/` | Backups, quarantine, undo manifests and the operation log (needed by **Restore from Backup**) |

## Safety

Original images are never deleted. Every change to a label or image is backed up
first and can be undone with **↩ Restore from Backup** in the pipeline dialog.
