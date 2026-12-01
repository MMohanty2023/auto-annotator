import importlib
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "brand_accuracy_tool"


class PlatformStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(APP_DIR))

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(APP_DIR))

    def test_all_navigation_pages_are_importable_and_renderable(self):
        page_names = (
            "dashboard",
            "dataset_upload",
            "excel_mapping",
            "model_config",
            "accuracy_testing",
            "auto_annotation",
            "manual_annotation",
            "image_review",
            "brand_analysis",
            "folder_analysis",
            "quality_analysis",
            "annotation_comparison",
            "reports",
            "history",
            "settings_page",
        )

        for page_name in page_names:
            module = importlib.import_module(f"pages.{page_name}")
            self.assertTrue(callable(getattr(module, "render", None)), page_name)

    def test_application_module_imports(self):
        module = importlib.import_module("app")
        self.assertTrue(callable(module.main))


if __name__ == "__main__":
    unittest.main()
