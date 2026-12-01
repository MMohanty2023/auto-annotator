# Reference-Guided Brand Auto-Annotation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the existing “Annotate for All” workflow so one manually annotated brand image can generate dimension- and packaging-aware annotations for the remaining images in that brand folder.

**Architecture:** Keep the existing PyQt UI, worker thread, review-preview, CSV report, and undo flow. Extract the reference-transfer calculations into pure, testable helpers: validated ORB/homography first, then a multi-scale template/edge fallback, with confidence and plausibility checks before saving. The UI will continue to treat weak results as review-only and preserve existing labels.

**Tech Stack:** Python, OpenCV, NumPy, PyQt5, unittest.

**Spec:** `docs/superpowers/specs/2026-11-12-reference-guided-auto-annotation-design.md`

## Global Constraints

- One manually annotated reference image is required per brand folder.
- Name-only, symbol-only, and name-plus-symbol modes must remain available.
- Target image dimensions and visual scale must be used when producing each box.
- Existing label files must never be overwritten automatically.
- Weak, invalid, unreadable, and unmatched images must be reported for review.
- Existing manual annotation, crop, save, and undo behavior must remain intact.

## Review Focus

- Large aspect-ratio changes between reference and target must not produce out-of-bounds boxes.
- Bottle, can, and box images with weak feature texture must use the fallback or remain review-only.
- Multiple reference boxes must preserve their relative positions and dimensions.
- A target with no reliable match must not receive a false auto-saved annotation.
- Existing labels and user-edited generated labels must remain protected by the current manifest/undo rules.

### Task 1: Reference-transfer pure helpers

**Files:**
- Modify: `annotation_core.py` reference-transfer functions near `transfer_annotations_by_visual_alignment`.
- Test: `tests/test_annotation_core.py`.

**Interfaces:**
- Keep `transfer_annotations_by_visual_alignment(reference_image, target_image, annotations)` compatible with the worker.
- Add focused pure helpers for box projection, bounds validation, and fallback matching.

- [ ] Write failing tests for scale/translation projection, box clamping, invalid-box rejection, and weak-match reporting.
- [ ] Run those tests and verify they fail for the missing/incorrect behavior.
- [ ] Implement validated homography projection and the multi-scale fallback with deterministic confidence scores.
- [ ] Run focused tests and verify they pass.

### Task 2: Worker and review integration

**Files:**
- Modify: `annotation_core.py` in `AnnotationBatchWorker`.
- Test: `tests/test_annotation_core.py` worker-facing result behavior where feasible.

**Interfaces:**
- Preserve existing worker signals and result keys.
- Keep high-confidence outputs eligible for save, while low-confidence outputs remain in `previews`.

- [ ] Add tests proving existing label files are skipped and weak matches are not saved.
- [ ] Run the tests to verify the new assertions fail before implementation.
- [ ] Wire fallback selection, mode metadata, and per-image status into the existing worker without changing manual save behavior.
- [ ] Run focused tests and verify they pass.

### Task 3: UI behavior and end-to-end verification

**Files:**
- Modify: `annotation_core.py` in `AnnotationTool.annotate_for_all` and its status/report handlers only if required.
- Test/verify: `tests/test_annotation_core.py`, `annotation_core.py`.

- [ ] Verify the side option requires exactly one saved reference image and keeps mode selection intact.
- [ ] Verify generated preview boxes appear through the existing review grid and undo manifest.
- [ ] Compile the application and run the complete available test suite.
- [ ] Report any unrelated pre-existing test failures separately, without weakening the new checks.
