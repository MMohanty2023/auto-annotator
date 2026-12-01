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
    def test_name_and_symbol_mode_unions_boxes_into_one_target(self):
        annotations = [
            {"class": "0", "x1": 10, "y1": 20, "x2": 40, "y2": 50},
            {"class": "0", "x1": 35, "y1": 10, "x2": 70, "y2": 30},
        ]

        prepared = annotations_for_mode(annotations, "Name + Symbol")

        self.assertEqual(prepared, [{
            "class": "0", "x1": 10.0, "y1": 10.0,
            "x2": 70.0, "y2": 50.0,
        }])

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


if __name__ == "__main__":
    unittest.main()
