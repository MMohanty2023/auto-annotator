# Smart Beverage Auto-Annotation Design

## Intent

Add a fast batch auto-annotation workflow to the existing PyQt annotation tool for beverage brand folders. The workflow must support brand name only, symbol only, and name plus symbol, while preserving the existing crop, rename, manual editing, and YOLO label format.

## Goals

- Run a user-selected custom YOLO model over one root folder containing brand folders.
- Process 10 to 1000+ images without opening each image manually.
- Filter detections by annotation mode: `name`, `symbol`, or `name + symbol`.
- Write YOLO `.txt` labels using the brand folder's class ID.
- Keep a report of annotated, skipped, unreadable, and no-detection images.
- Allow the user to choose whether existing labels are overwritten.

## Non-goals

- Training a custom YOLO model inside this desktop tool.
- Claiming that the existing OCR script can reliably detect symbols.
- Automatically identifying whether a package is a bottle, can, or box without model support.

## Constraints and assumptions

- The selected model must be trained for the user's visual classes. For mode filtering, model class names should contain `name`/`text` and `symbol`/`logo`; otherwise the tool will treat detections as generic and warn that mode filtering cannot distinguish them.
- Every detection retained for a brand folder is written with that folder's class ID, matching the current `classes.txt` and `run_class_sync` workflow.
- Existing labels are preserved by default and overwritten only after explicit selection.
- Low-confidence detections are excluded by the configured confidence threshold and reported for review.

## Approaches considered

1. Copy one reference box to every image: fastest to implement, but fails when bottle/can/box layouts or sizes differ.
2. OCR plus template matching: can help with names, but symbols and stylized packaging remain unreliable.
3. Custom YOLO inference with mode filtering and review reporting: requires a trained model, but is the best fit for fast, large-batch processing across packaging variants. This is the selected approach.

## User workflow

1. Run crop and rename as today.
2. Open the pipeline dialog, select the root folder and the custom YOLO model.
3. Select `Name only`, `Symbol only`, or `Name + Symbol`, set confidence, and choose overwrite behavior.
4. Run auto-annotation for all brand folders.
5. Open the generated report and manually review the skipped/low-confidence images in the existing annotation editor.

## Safety

The tool must not delete images. It writes only label files and a report, and it must not overwrite existing labels unless the user enables overwrite.
