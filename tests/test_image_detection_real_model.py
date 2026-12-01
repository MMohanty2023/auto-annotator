"""
Acceptance tests with the ACTUAL connected model (best.pt) and ACTUAL dataset images.
Skipped automatically if the model file, the dataset or ultralytics is not available.
Uses a temporary database and upload folder, so the real application database is untouched.
"""

import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parents[1] / "brand_accuracy_tool"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

MODEL = Path(os.environ.get("BRAND_MODEL_PATH",
                            r"C:\Users\ANUVAB MOHANTY\Downloads\New folder\New folder\best.pt"))
DATASET = Path(os.environ.get("BRAND_DATASET_DIR",
                              r"C:\Users\ANUVAB MOHANTY\Downloads\New folder\New folder\images"))

try:
    import ultralytics  # noqa: F401
    HAVE_YOLO = True
except Exception:
    HAVE_YOLO = False


@unittest.skipUnless(HAVE_YOLO and MODEL.is_file() and DATASET.is_dir(), "real model / dataset not available")
class RealModelAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adapters.model_adapter import create_model_adapter
        from core import image_detection as det
        from database.detection_store import DetectionStore

        cls.det = det
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        cls.store = DetectionStore(cls.tmpdir / "acceptance.db")
        cls.adapter = create_model_adapter({"backend": "YOLO (Ultralytics .pt)", "model_path": str(MODEL),
                                            "confidence_threshold": 0.50, "model_version": "acceptance"})
        ok, msg = cls.adapter.load()
        assert ok, msg

        # 12 real images from 6 different brands
        all_imgs = sorted(p for p in DATASET.iterdir() if det.is_supported_image(p.name))
        by_brand = {}
        for p in all_imgs:
            by_brand.setdefault(p.name.split("__")[0], []).append(p)
        brands = list(by_brand)[::max(1, len(by_brand) // 6)][:6]
        cls.sources = [p for b in brands for p in by_brand[b][:2]]

        # Same image re-encoded into every supported format, plus a corrupt file
        from PIL import Image
        conv_dir = cls.tmpdir / "formats"
        conv_dir.mkdir()
        base = cls.sources[0]
        cls.format_files = []
        with Image.open(base) as im:
            im = im.convert("RGB")
            for ext in ("png", "webp", "bmp", "tiff", "jpeg"):
                out = conv_dir / f"{base.stem}.{ext}"
                im.save(out)
                cls.format_files.append(out)
        cls.corrupt = conv_dir / "corrupt__broken.jpg"
        cls.corrupt.write_bytes(b"\xff\xd8\xff this is not a real jpeg")

        # Simulate browser uploads (bytes -> local upload store)
        items = []
        for p in cls.sources + cls.format_files + [cls.corrupt]:
            items.append(det.store_uploaded_image(p.name, p.read_bytes(), upload_dir=cls.tmpdir / "uploads"))
        cls.run_id, cls.counts = det.run_detection_batch(items, cls.adapter, cls.store, input_mode="upload")
        cls.results = cls.store.get_run_results(cls.run_id)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_01_all_formats_processed_and_failure_isolated(self):
        self.assertEqual(self.counts["total"], len(self.sources) + 6)
        self.assertEqual(self.counts["failed"], 1)  # only the corrupt file
        failed = [r for r in self.results if r["prediction_state"] != "OK"]
        self.assertEqual([r["image_name"] for r in failed], ["corrupt__broken.jpg"])
        names = {r["image_name"] for r in self.results if r["prediction_state"] == "OK"}
        for f in self.format_files:
            self.assertIn(f.name, names)

    def test_02_predictions_are_genuine_model_output(self):
        # Re-running the model directly on the original file gives the same prediction that was stored.
        for r in self.results[:4]:
            src = next(p for p in self.sources if p.name == r["image_name"])
            direct = self.adapter.predict(src)
            self.assertEqual(direct["predicted_brand"], r["predicted_brand"])
            self.assertAlmostEqual(direct["confidence"] or 0.0, r["confidence"] or 0.0, places=4)
            if r["predicted_brand"] != "NO DETECTION":
                self.assertIn(r["predicted_brand"], self.adapter.class_names.values())
                self.assertEqual(self.adapter.class_names[int(r["predicted_brand_id"])], r["predicted_brand"])
            self.assertGreater(r["processing_time_ms"], 0)

    def test_03_no_ground_truth_means_not_evaluated(self):
        rows = self.det.build_evaluation_rows(self.results, self.store, use_name_suggestions=False)
        ok_rows = [r for r in rows if r["prediction_state"] == "OK"]
        self.assertTrue(all(r["status"] == self.det.GT_MISSING for r in ok_rows))
        self.assertIsNone(self.det.summarize(rows)["verified_accuracy"])
        # with suggestions enabled they become NEEDS MANUAL VERIFICATION, still not counted
        rows = self.det.build_evaluation_rows(self.results, self.store, use_name_suggestions=True)
        src_rows = [r for r in rows if r["image_name"] in {p.name for p in self.sources}]
        self.assertTrue(all(r["status"] == self.det.NEEDS_REVIEW for r in src_rows))
        self.assertEqual(self.det.summarize(rows)["verified"], 0)

    def test_04_manual_ground_truth_then_correct_incorrect_and_accuracy(self):
        det = self.det
        src_names = {p.name for p in self.sources}
        src_results = [r for r in self.results if r["image_name"] in src_names]
        # Human enters the true brand for each image (taken from the curated dataset label).
        for r in src_results:
            self.store.save_verified_gt(r["image_hash"], r["image_name"], r["source_path"],
                                        brand_name=r["image_name"].split("__")[0], source="manual",
                                        verified_by="acceptance-test",
                                        model_prediction=r["predicted_brand"], model_confidence=r["confidence"])
        rows = det.build_evaluation_rows(self.results, self.store, class_names=self.adapter.class_names,
                                         use_name_suggestions=False)
        src_rows = [r for r in rows if r["image_name"] in src_names]
        expected_correct = sum(1 for r in src_rows
                               if r["predicted_brand"] and r["predicted_brand"].lower() == r["actual_brand"].lower())
        for r in src_rows:
            self.assertIn(r["status"], (det.CORRECT, det.INCORRECT))
            self.assertEqual(r["individual_correctness"], 100.0 if r["status"] == det.CORRECT else 0.0)
        s = det.summarize(rows)
        verified = len(src_rows)
        self.assertEqual(s["verified"], verified)
        self.assertEqual(s["correct"], expected_correct)
        self.assertAlmostEqual(s["verified_accuracy"], expected_correct / verified * 100)
        # Confidence is reported separately and is not the accuracy figure
        self.assertIn("avg_confidence", s["metrics"])
        # Format copies & corrupt file have no GT -> excluded
        self.assertEqual(s["failed"], 1)
        self.assertEqual(len(self.store.get_audit_log()), verified)
        print(f"\n[acceptance] real model: {expected_correct}/{verified} correct "
              f"({s['verified_accuracy']:.1f}%), avg confidence {s['metrics']['avg_confidence']:.1f}%")

    def test_05_reports_export(self):
        det = self.det
        rows = det.build_evaluation_rows(self.results, self.store, class_names=self.adapter.class_names)
        s = det.summarize(rows)
        frames = det.build_report_frames(rows, s, self.store.get_run(self.run_id), audit=self.store.get_audit_log())
        xl = pd.read_excel(io.BytesIO(det.excel_bytes(frames)), sheet_name=None)
        for sheet in ("Image Results", "Overall Accuracy", "Brand-wise Accuracy", "Category-wise Accuracy",
                      "Misclassified Images", "Unverified Images", "Low Confidence Images", "GT Audit History"):
            self.assertIn(sheet, xl)
        self.assertEqual(len(xl["Image Results"]), len(self.results))
        paths = det.save_reports(frames, self.tmpdir / "reports", "ACCEPT")
        self.assertTrue(paths["excel"].is_file() and paths["csv"].is_file())
        csv = pd.read_csv(paths["csv"])
        self.assertEqual(len(csv), len(self.results))

    def test_06_original_images_untouched(self):
        for p in self.sources:
            stored = next(r for r in self.results if r["image_name"] == p.name)
            self.assertEqual(Path(stored["image_path"]).read_bytes(), p.read_bytes())


if __name__ == "__main__":
    unittest.main()
