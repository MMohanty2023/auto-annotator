import unittest
from types import SimpleNamespace

from annotation_core import (
    ImagePreviewDialog,
    detection_to_yolo_line,
    filter_detections,
    read_class_names,
)
from PyQt5.QtCore import QPoint
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication


class AnnotationCoreTests(unittest.TestCase):
    def test_image_preview_detects_resize_handle_at_box_corner(self):
        app = QApplication.instance() or QApplication([])
        widget = SimpleNamespace(
            image_path="missing.png",
            image_width=100,
            image_height=100,
            qpixmap=QPixmap(100, 100),
            annotations=[{"x1": 20, "y1": 20, "x2": 80, "y2": 80}],
        )
        dialog = ImagePreviewDialog([widget], 0)
        dialog.selected_idx = 0

        self.assertEqual(dialog.get_handle_at(QPoint(360, 160)), "TL")
        dialog.close()
        app.processEvents()

    def test_mode_filters_name_symbol_and_both(self):
        detections = [
            {"class_id": 0, "box": (10, 20, 50, 60), "confidence": 0.9},
            {"class_id": 1, "box": (60, 20, 90, 50), "confidence": 0.8},
            {"class_id": 2, "box": (5, 5, 15, 15), "confidence": 0.7},
        ]
        names = {0: "brand_name", 1: "brand_symbol", 2: "background"}

        self.assertEqual([d["class_id"] for d in filter_detections(detections, names, "name")], [0])
        self.assertEqual([d["class_id"] for d in filter_detections(detections, names, "symbol")], [1])
        self.assertEqual([d["class_id"] for d in filter_detections(detections, names, "name_symbol")], [0, 1])

    def test_unknown_class_is_kept_for_all_mode_but_not_name_or_symbol(self):
        detection = {"class_id": 7, "box": (0, 0, 10, 10), "confidence": 0.9}
        names = {7: "brand_xyz"}

        self.assertEqual(filter_detections([detection], names, "name_symbol"), [detection])
        self.assertEqual(filter_detections([detection], names, "name"), [])
        self.assertEqual(filter_detections([detection], names, "symbol"), [])

    def test_detection_is_serialized_as_normalized_yolo_line(self):
        detection = {"box": (10, 20, 50, 60)}
        self.assertEqual(
            detection_to_yolo_line(detection, 100, 100, 4),
            "4 0.300000 0.400000 0.400000 0.400000",
        )

    def test_invalid_box_is_rejected(self):
        with self.assertRaises(ValueError):
            detection_to_yolo_line({"box": (30, 10, 20, 50)}, 100, 100, 1)

    def test_class_names_are_mapped_to_ids(self):
        self.assertEqual(read_class_names(["Acme", "Other"]), {"Acme": 0, "Other": 1})


if __name__ == "__main__":
    unittest.main()
