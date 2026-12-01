import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from annotation_core import (
    annotations_to_yolo_label_text,
    annotations_for_mode,
    project_annotation_box,
    tighten_annotation_box,
    transfer_annotations_by_visual_alignment,
)


class ReferenceAutoAnnotationTests(unittest.TestCase):
    def test_name_and_symbol_mode_keeps_boxes_separate(self):
        # Spec: name and symbol are separate annotations, never one merged box.
        annotations = [
            {"class": "0", "x1": 10, "y1": 20, "x2": 40, "y2": 50},
            {"class": "0", "x1": 35, "y1": 10, "x2": 70, "y2": 30},
        ]

        prepared = annotations_for_mode(annotations, "Name + Symbol", (100, 100))

        self.assertEqual(prepared, annotations)

    def test_single_modes_require_exactly_one_box(self):
        one = [{"class": "0", "x1": 10, "y1": 20, "x2": 40, "y2": 50}]
        two = one + [{"class": "0", "x1": 50, "y1": 50, "x2": 80, "y2": 80}]
        self.assertEqual(annotations_for_mode(one, "Name Only", (100, 100)), one)
        self.assertEqual(annotations_for_mode(two, "Symbol Only", (100, 100)), [])

    def test_name_and_symbol_fallback_keeps_relative_layout(self):
        reference = np.zeros((120, 120, 3), dtype=np.uint8)
        cv2.circle(reference, (52, 40), 12, (255, 255, 255), -1)
        cv2.rectangle(reference, (30, 62), (75, 78), (200, 200, 200), -1)
        target = np.zeros((180, 240, 3), dtype=np.uint8)
        patch = cv2.resize(reference[20:90, 20:85], (98, 106), interpolation=cv2.INTER_NEAREST)
        target[40:146, 100:198] = patch
        symbol = {"class": "0", "x1": 38, "y1": 26, "x2": 66, "y2": 54}
        name = {"class": "0", "x1": 28, "y1": 60, "x2": 77, "y2": 80}
        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.png"
            target_path = Path(directory) / "target.png"
            cv2.imwrite(str(reference_path), reference)
            cv2.imwrite(str(target_path), target)
            boxes, score, _ = transfer_annotations_by_visual_alignment(
                reference_path, target_path, [symbol, name])
        self.assertEqual(len(boxes), 2)
        self.assertGreaterEqual(score, 0.5)
        self.assertLess(boxes[0]["y2"], boxes[1]["y2"])        # symbol stays above name
        self.assertAlmostEqual(boxes[0]["x1"], 100 + (38 - 20) * 1.5, delta=8.0)

    def test_tighten_annotation_box_excludes_plain_background(self):
        image = np.full((100, 100, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (42, 38), (62, 68), (40, 120, 220), -1)
        annotation = {"class": "0", "x1": 30, "y1": 25, "x2": 75, "y2": 80}

        tightened = tighten_annotation_box(image, annotation)

        self.assertAlmostEqual(tightened["x1"], 40.0, delta=3.0)
        self.assertAlmostEqual(tightened["y1"], 36.0, delta=3.0)
        self.assertAlmostEqual(tightened["x2"], 64.0, delta=3.0)
        self.assertAlmostEqual(tightened["y2"], 70.0, delta=3.0)

    def test_tighten_annotation_box_preserves_box_on_complex_packaging(self):
        rng = np.random.default_rng(7)
        image = np.full((100, 100, 3), 50, dtype=np.uint8)
        image[32:73, 37:68] = rng.integers(20, 100, (41, 31, 3), dtype=np.uint8)
        cv2.rectangle(image, (42, 38), (62, 68), (40, 120, 220), -1)
        annotation = {"class": "0", "x1": 30, "y1": 25, "x2": 75, "y2": 80}

        tightened = tighten_annotation_box(image, annotation)

        self.assertEqual(tightened, annotation)

    def test_multiple_reference_boxes_are_serialized(self):
        annotations = [
            {"x1": 10, "y1": 20, "x2": 40, "y2": 60},
            {"x1": 60, "y1": 10, "x2": 90, "y2": 30},
        ]

        label_text = annotations_to_yolo_label_text(annotations, 100, 100)

        self.assertEqual(
            label_text,
            "0 0.250000 0.400000 0.300000 0.400000\n"
            "0 0.750000 0.200000 0.300000 0.200000\n",
        )

    def test_project_annotation_box_adapts_position_and_size(self):
        annotation = {"class": "0", "x1": 10, "y1": 20, "x2": 40, "y2": 60}
        homography = np.array(
            [[2.0, 0.0, 15.0], [0.0, 1.5, 10.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        projected = project_annotation_box(annotation, homography, 120, 120)

        self.assertEqual(projected["class"], "0")
        self.assertEqual(projected["x1"], 35.0)
        self.assertEqual(projected["y1"], 40.0)
        self.assertEqual(projected["x2"], 95.0)
        self.assertEqual(projected["y2"], 100.0)

    def test_reference_transfer_falls_back_to_multiscale_matching(self):
        reference = np.zeros((120, 120, 3), dtype=np.uint8)
        cv2.rectangle(reference, (30, 35), (75, 80), (255, 255, 255), -1)
        cv2.line(reference, (35, 40), (70, 75), (0, 0, 0), 3)

        target = np.zeros((180, 240, 3), dtype=np.uint8)
        patch = reference[25:90, 20:85]
        patch = cv2.resize(patch, (98, 98), interpolation=cv2.INTER_NEAREST)
        target[45:143, 105:203] = patch

        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.png"
            target_path = Path(directory) / "target.png"
            cv2.imwrite(str(reference_path), reference)
            cv2.imwrite(str(target_path), target)

            boxes, score, reason = transfer_annotations_by_visual_alignment(
                reference_path,
                target_path,
                [{"class": "0", "x1": 30, "y1": 35, "x2": 75, "y2": 80}],
            )

        self.assertEqual(len(boxes), 1)
        self.assertGreaterEqual(score, 0.5)
        self.assertIn("fallback", reason)
        self.assertAlmostEqual(boxes[0]["x1"], 120.0, delta=8.0)
        self.assertAlmostEqual(boxes[0]["y1"], 60.0, delta=8.0)
        self.assertAlmostEqual(boxes[0]["x2"], 188.0, delta=10.0)
        self.assertAlmostEqual(boxes[0]["y2"], 128.0, delta=10.0)


class ShapeSearchTests(unittest.TestCase):
    def test_small_dark_logo_is_found_large_and_inverted_as_preview(self):
        # Reference: small dark "foot" on a light bottle label.
        reference = np.full((200, 80, 3), 230, dtype=np.uint8)
        cv2.ellipse(reference, (40, 150), (8, 14), 0, 0, 360, (60, 40, 30), -1)
        cv2.circle(reference, (48, 132), 4, (60, 40, 30), -1)
        # Target: same shape, 6x larger, light on a dark board.
        target = np.full((400, 300, 3), (120, 30, 20), dtype=np.uint8)
        cv2.ellipse(target, (150, 250), (48, 84), 0, 0, 360, (220, 220, 220), -1)
        cv2.circle(target, (198, 142), 24, (220, 220, 220), -1)
        box = {"class": "0", "x1": 28, "y1": 124, "x2": 56, "y2": 168}
        with tempfile.TemporaryDirectory() as directory:
            reference_path = Path(directory) / "reference.png"
            target_path = Path(directory) / "target.png"
            cv2.imwrite(str(reference_path), reference)
            cv2.imwrite(str(target_path), target)
            boxes, score, reason = transfer_annotations_by_visual_alignment(
                reference_path, target_path, [box])
        self.assertTrue(reason.startswith("shape search"), reason)   # always a preview
        self.assertEqual(len(boxes), 1)
        found = boxes[0]
        self.assertAlmostEqual((found["x1"] + found["x2"]) / 2, 156, delta=25)
        self.assertAlmostEqual((found["y1"] + found["y2"]) / 2, 210, delta=40)
        self.assertGreater(found["x2"] - found["x1"], 100)            # found at large scale


if __name__ == "__main__":
    unittest.main()
