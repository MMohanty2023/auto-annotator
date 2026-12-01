"""Unit tests for the AI Image Detection & Accuracy Testing feature (verification rules, metrics, GT store)."""

import io
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parents[1] / "brand_accuracy_tool"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import image_detection as det  # noqa: E402
from core.accuracy_metrics import evaluate_predictions  # noqa: E402
from database.detection_store import DetectionStore  # noqa: E402


def _result(name, pred, conf=0.9, h=None, top3=None, state="OK", err=""):
    return {"id": hash(name) % 100000, "run_id": 1, "image_hash": h or ("h_" + name), "image_name": name,
            "image_path": name, "source_path": name, "relative_folder": "", "predicted_brand": pred,
            "predicted_brand_id": "1", "confidence": conf,
            "top3_predictions": top3 if top3 is not None else ([{"brand": pred, "brand_id": "1", "confidence": conf}]
                                                               if pred and pred != "NO DETECTION" else []),
            "raw_detections": [], "processing_time_ms": 10.0, "prediction_state": state, "error_message": err}


class StatusRuleTests(unittest.TestCase):
    def test_no_ground_truth_is_never_correct(self):
        gt = {"actual_brand": "", "gt_verified": False}
        self.assertEqual(det.compute_status(_result("a.jpg", "Coca-Cola", 0.99), gt), det.GT_MISSING)
        self.assertIsNone(det.individual_correctness(det.GT_MISSING))

    def test_suggestion_or_unverified_label_needs_manual_verification(self):
        self.assertEqual(det.compute_status(_result("a.jpg", "X"), {"suggested_brand": "X", "gt_verified": False}),
                         det.NEEDS_REVIEW)
        self.assertEqual(det.compute_status(_result("a.jpg", "X"), {"actual_brand": "X", "gt_verified": False}),
                         det.NEEDS_REVIEW)

    def test_verified_correct_and_high_confidence_incorrect(self):
        gt = {"actual_brand": "Coca-Cola", "gt_verified": True}
        ok = det.compute_status(_result("a.jpg", "coca cola", 0.96), gt)
        bad = det.compute_status(_result("b.jpg", "Pepsi", 0.95), gt)
        self.assertEqual(ok, det.CORRECT)
        self.assertEqual(bad, det.INCORRECT)
        self.assertEqual(det.individual_correctness(ok), 100.0)
        self.assertEqual(det.individual_correctness(bad), 0.0)

    def test_no_detection_with_verified_gt_is_incorrect(self):
        gt = {"actual_brand": "Coca-Cola", "gt_verified": True}
        self.assertEqual(det.compute_status(_result("a.jpg", "NO DETECTION", 0.0), gt), det.INCORRECT)

    def test_failures(self):
        gt = {"actual_brand": "A", "gt_verified": True}
        self.assertEqual(det.compute_status(_result("a.jpg", None, None, state=det.PREDICTION_FAILED, err="boom"), gt),
                         det.PREDICTION_FAILED)
        self.assertEqual(det.compute_status(_result("a.jpg", None, None, state=det.MODEL_NOT_CONNECTED,
                                                    err="MODEL NOT CONNECTED"), gt), det.MODEL_NOT_CONNECTED)

    def test_filename_suggestion(self):
        self.assertEqual(det.suggest_label_from_name("Rico Bay__Rico Bay_3.jpg"), "Rico Bay")
        self.assertEqual(det.suggest_label_from_name("x.jpg", "images/Stark"), "Stark")
        self.assertEqual(det.suggest_label_from_name("x.jpg", "images"), "")


class StoreAndEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = DetectionStore(Path(self.tmp.name) / "t.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_gt_create_correct_revoke_with_audit(self):
        self.store.save_verified_gt("h1", "a.jpg", "a.jpg", "Pepsi", source="manual", verified_by="tester",
                                    model_prediction="Pepsi", model_confidence=0.95)
        self.store.save_verified_gt("h1", "a.jpg", "a.jpg", "Coca-Cola", verified_by="tester")
        self.assertEqual(self.store.get_verified_gt("h1")["brand_name"], "Coca-Cola")
        self.assertTrue(self.store.revoke_verified_gt("h1", "tester"))
        self.assertIsNone(self.store.get_verified_gt("h1"))
        actions = [a["action"] for a in self.store.get_audit_log("h1")]
        self.assertEqual(actions, ["REVOKE", "CORRECT", "CREATE"])

    def test_empty_brand_rejected(self):
        with self.assertRaises(ValueError):
            self.store.save_verified_gt("h1", "a.jpg", "a.jpg", "  ")

    def test_running_detection_never_creates_ground_truth(self):
        class Adapter:
            connected = True
            backend_name = "test double"
            config = {"model_path": "", "confidence_threshold": 0.5}
            class_names = {}

            def predict(self, path):
                if "bad" in str(path):
                    raise RuntimeError("corrupt image")
                return {"predicted_brand": "Pepsi", "predicted_brand_id": "3", "confidence": 0.9,
                        "top3_predictions": [], "raw_detections": [], "processing_time_ms": 1.0, "error": None}

        imgs = []
        for n in ("good1.png", "bad.png", "good2.png"):
            p = Path(self.tmp.name) / n
            p.write_bytes(b"not really an image " + n.encode())
            imgs.append({"image_name": n, "image_path": str(p), "source_path": str(p), "relative_folder": "",
                         "image_hash": ""})
        run_id, counts = det.run_detection_batch(imgs, Adapter(), self.store)
        self.assertEqual(counts, {"total": 3, "processed": 2, "failed": 1})  # continued after the failure
        results = self.store.get_run_results(run_id)
        self.assertEqual(len(results), 3)
        self.assertEqual(self.store.get_verified_gt_map(r["image_hash"] for r in results), {})
        rows = det.build_evaluation_rows(results, self.store, use_name_suggestions=False)
        self.assertEqual([r["status"] for r in rows], [det.GT_MISSING, det.PREDICTION_FAILED, det.GT_MISSING])
        self.assertIsNone(det.summarize(rows)["verified_accuracy"])

    def test_model_not_connected_run(self):
        class Off:
            connected = False
            backend_name = "Not Connected"
            config = {}
        p = Path(self.tmp.name) / "x.png"
        p.write_bytes(b"x")
        run_id, counts = det.run_detection_batch(
            [{"image_name": "x.png", "image_path": str(p), "source_path": str(p), "relative_folder": ""}], Off(), self.store)
        rows = det.build_evaluation_rows(self.store.get_run_results(run_id), self.store)
        self.assertEqual(rows[0]["status"], det.MODEL_NOT_CONNECTED)
        self.assertEqual(counts["failed"], 1)

    def test_accuracy_uses_only_verified_and_sheet_matching(self):
        results = [_result("a.jpg", "Coca-Cola"), _result("b.jpg", "Pepsi", 0.95), _result("c.jpg", "Fanta"),
                   _result("d.jpg", "NO DETECTION", 0.0)]
        self.store.save_verified_gt("h_a.jpg", "a.jpg", "a.jpg", "Coca-Cola")
        self.store.save_verified_gt("h_b.jpg", "b.jpg", "b.jpg", "Coca-Cola")
        sheet_df = pd.DataFrame({"Image Name": ["d.jpg", "c.jpg"], "Brand": ["Sprite", "Fanta"],
                                 "Verified": ["yes", "no"]})
        sheet = det.SheetGroundTruth(sheet_df, {"image_name": "Image Name", "brand_name": "Brand",
                                                "correct_annotation": "Verified"})
        rows = det.build_evaluation_rows(results, self.store, sheet, use_name_suggestions=False)
        status = {r["image_name"]: r["status"] for r in rows}
        self.assertEqual(status, {"a.jpg": det.CORRECT, "b.jpg": det.INCORRECT,
                                  "c.jpg": det.NEEDS_REVIEW, "d.jpg": det.INCORRECT})
        s = det.summarize(rows)
        self.assertEqual((s["correct"], s["incorrect"], s["verified"]), (1, 2, 3))
        self.assertAlmostEqual(s["verified_accuracy"], 100 / 3)
        self.assertEqual(s["metrics"]["verified_images"], 3)
        # Top-3 counts the NO DETECTION image as a miss (1 hit of 3 verified).
        self.assertAlmostEqual(s["metrics"]["top3_accuracy"], 33.33, places=2)

    def test_reports_export(self):
        results = [_result("a.jpg", "Coca-Cola"), _result("b.jpg", "Pepsi", 0.55)]
        self.store.save_verified_gt("h_a.jpg", "a.jpg", "a.jpg", "Coca-Cola", category="Soda")
        self.store.save_verified_gt("h_b.jpg", "b.jpg", "b.jpg", "Coca-Cola", category="Soda")
        rows = det.build_evaluation_rows(results, self.store, use_name_suggestions=False)
        frames = det.build_report_frames(rows, det.summarize(rows), {"run_uid": "T"}, audit=self.store.get_audit_log())
        for sheet in ("Image Results", "Overall Accuracy", "Brand-wise Accuracy", "Category-wise Accuracy",
                      "Misclassified Images", "Unverified Images", "Low Confidence Images"):
            self.assertIn(sheet, frames)
        cols = set(frames["Image Results"].columns)
        for c in ("Image Name", "Image Path", "Predicted Brand", "Actual Brand", "Predicted Brand ID",
                  "Actual Brand ID", "Category", "Confidence Score (%)", "Top 3 Predictions",
                  "Verification Status", "Correct/Incorrect", "Processing Time (ms)", "Model Version"):
            self.assertIn(c, cols)
        self.assertEqual(len(frames["Misclassified Images"]), 1)
        self.assertEqual(len(frames["Low Confidence Images"]), 1)
        xl = pd.read_excel(io.BytesIO(det.excel_bytes(frames)), sheet_name=None)
        self.assertIn("Overall Accuracy", xl)
        overall = dict(zip(xl["Overall Accuracy"]["Metric"], xl["Overall Accuracy"]["Value"]))
        self.assertEqual(float(overall["Overall Verified Accuracy (%)"]), 50.0)


class MetricFixTests(unittest.TestCase):
    def test_macro_average_ignores_predicted_only_labels(self):
        rows = [
            {"gt_verified": True, "actual_brand": "A", "predicted_brand": "A", "confidence": 0.9, "top3_predictions": []},
            {"gt_verified": True, "actual_brand": "B", "predicted_brand": "NO DETECTION", "confidence": 0.0,
             "top3_predictions": []},
        ]
        m = evaluate_predictions(rows)
        # recall: A=1, B=0 -> 50 (previously diluted by a fake 'NO DETECTION' class)
        self.assertEqual(m["recall_macro"], 50.0)
        self.assertEqual(m["top3_accuracy"], 50.0)
        self.assertEqual(m["avg_confidence"], 90.0)  # NO DETECTION excluded from confidence average


if __name__ == "__main__":
    unittest.main()


class PageImportTests(unittest.TestCase):
    def test_page_registered_and_renderable(self):
        import importlib
        page = importlib.import_module("pages.image_detection")
        self.assertTrue(callable(page.render))
        app = importlib.import_module("app")
        self.assertIn("AI Image Detection & Accuracy", app.NAV_PAGES)
