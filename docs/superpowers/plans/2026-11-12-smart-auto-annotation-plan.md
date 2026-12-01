# Smart Beverage Auto-Annotation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add custom-YOLO batch auto-annotation with name/symbol mode filtering to the existing PyQt tool.

**Architecture:** Keep pure label/detection selection helpers in `annotation_core.py` so they can be tested without PyQt or model loading. Add the UI controls and batch runner to `PipelineControlDialog` in `Annotation.py`, using the brand folder name and `classes.txt` to determine output class IDs.

**Tech Stack:** Python, OpenCV, Ultralytics YOLO, PyQt5, unittest/pytest-compatible tests.

**Spec:** `docs/superpowers/specs/2026-11-12-smart-auto-annotation-design.md`

## Global Constraints

- No image deletion.
- Existing labels are preserved unless overwrite is explicitly enabled.
- Output labels remain normalized YOLO format.
- Mode filtering depends on model class names containing name/text and symbol/logo terms.

## Review Focus

- A model with list-style or dict-style `names` must map class IDs consistently.
- A `Name + Symbol` result must retain both detections without duplicate boxes.
- A brand folder missing from `classes.txt` must be reported, not silently assigned a wrong ID.
- Existing labels must not be overwritten by default.
- Unreadable images and no-detection images must be reported while batch processing continues.

### Task 1: Pure detection and label helpers

**Files:**
- Create: `annotation_core.py`
- Test: `tests/test_annotation_core.py`

**Interfaces:**
- `filter_detections(detections, class_names, mode) -> list[dict]`
- `detection_to_yolo_line(detection, image_width, image_height, output_class_id) -> str`
- `read_class_names(path) -> dict[str, int]`

- [ ] Write failing tests for mode filtering, normalized YOLO output, class-name mappings, and invalid boxes.
- [ ] Run the focused tests and verify they fail because the module/functions do not exist.
- [ ] Implement the minimal helpers with deterministic ordering and clamped coordinates.
- [ ] Run the focused tests and verify they pass.

### Task 2: Pipeline UI and batch inference

**Files:**
- Modify: `Annotation.py` in `PipelineControlDialog`.
- Modify: `Annotation.py` imports to use `annotation_core.py`.

**Interfaces:**
- Add model-path, mode, confidence, and overwrite controls.
- Add `run_auto_annotation()` to process every brand folder under the input path.

- [ ] Add controls and validation for model path, input path, mode, confidence, and overwrite.
- [ ] Implement batch inference, label writing, progress logging, and CSV report generation.
- [ ] Preserve existing labels unless overwrite is selected.
- [ ] Run syntax/static checks and focused helper tests.

### Task 3: Integration verification

**Files:**
- Test: `tests/test_annotation_core.py`
- Verify: `Annotation.py`

- [ ] Run all available tests.
- [ ] Compile both Python application files without executing the GUI.
- [ ] Inspect the diff and verify no image-deletion or unrelated pipeline behavior changed.
