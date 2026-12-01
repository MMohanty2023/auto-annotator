import csv
import tempfile
import unittest
from pathlib import Path

from annotation_core import calculate_prediction_csv_accuracy


class ModelAccuracyTests(unittest.TestCase):
    def test_accuracy_uses_explicit_ground_truth_when_available(self):
        rows = [
            {"Folder": r"images\Acme", "Predicted_Bottle": "Acme", "Ground_Truth": "Acme"},
            {"Folder": r"images\Acme", "Predicted_Bottle": "Other", "Ground_Truth": "Acme"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

            result = calculate_prediction_csv_accuracy(path)

        self.assertEqual(result["total"], 2)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 50.0)
        self.assertEqual(result["ground_truth_source"], "Ground_Truth")

    def test_folder_name_is_only_a_provisional_fallback(self):
        rows = [{"Folder": r"images\Acme", "Predicted_Bottle": "Acme"}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

            result = calculate_prediction_csv_accuracy(path)

        self.assertEqual(result["accuracy"], 100.0)
        self.assertEqual(result["ground_truth_source"], "Folder (provisional)")


if __name__ == "__main__":
    unittest.main()
