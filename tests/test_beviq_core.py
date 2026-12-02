"""Brand database, annotation store, validation, volume parsing, export and metrics."""

import json

import cv2
import numpy as np
import pytest

from beviq.ai.text import parse_volume
from beviq.data.db import Database
from beviq.data.store import AnnotationStore
from beviq.data.validation import find_duplicates, validate_folder
from beviq import evaluation, export


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("BEVIQ_WORKSPACE", str(tmp_path / "ws"))
    return AnnotationStore(Database(tmp_path / "test.db"))


def make_dataset(root):
    for brand in ("Coca-Cola", "Pepsi"):
        folder = root / brand
        folder.mkdir(parents=True)
        for i in range(3):
            img = np.full((100, 200, 3), 40 * i, np.uint8)
            cv2.rectangle(img, (20 + i, 20), (80, 60), (255, 255, 255), -1)
            cv2.imwrite(str(folder / f"{brand}_{i}.jpg"), img)
    (root / "Coca-Cola" / "Coca-Cola_0.txt").write_text("0 0.25 0.4 0.3 0.4\n")
    (root / "Coca-Cola" / "Coca-Cola_1.txt").write_text("")
    return root


# ------------------------------------------------------------- brands
def test_brand_ids_are_stable_and_never_reused(store):
    coke = store.brands.add("Coca-Cola", ["Coke", "Coca Cola"], "Soft drink")
    pepsi = store.brands.add("Pepsi")
    assert coke["code"] == "001" and pepsi["code"] == "002"
    with pytest.raises(ValueError):
        store.brands.add("coke")                      # alias of an existing brand
    store.brands.delete(pepsi["id"])
    assert store.brands.add("Sprite")["id"] == 3      # 2 is never reused
    assert store.brands.by_name("COKE")["id"] == coke["id"]


def test_brand_used_by_annotation_can_only_be_deactivated(store, tmp_path):
    make_dataset(tmp_path / "data")
    store.import_dataset(tmp_path / "data")
    brand = store.brands.by_name("Coca-Cola")
    with pytest.raises(ValueError):
        store.brands.delete(brand["id"])
    assert store.brands.deactivate(brand["id"])["active"] is False


def test_brand_import_csv_updates_without_duplicates(store, tmp_path):
    store.brands.add("Pepsi")
    csv_path = tmp_path / "brands.csv"
    csv_path.write_text("name,aliases,category\nPepsi,Pepsi Cola,Soft drink\nRed Bull,RedBull,Energy\n")
    assert store.brands.import_file(csv_path) == {"added": 1, "updated": 1, "skipped": 0}
    assert store.brands.by_name("pepsi cola")["code"] == "001"
    out = store.brands.export_csv(tmp_path / "out.csv")
    assert "Red Bull" in out.read_text(encoding="utf-8-sig")


# ------------------------------------------------------------ dataset
def test_import_dataset_reads_labels_as_unreviewed(store, tmp_path):
    root = make_dataset(tmp_path / "data")
    report = store.import_dataset(root)
    assert report["images_added"] == 6 and report["labels_imported"] == 1
    imported = store.annotations(source="imported")
    assert imported[0]["status"] == "pending" and imported[0]["category"] == "unspecified"
    assert imported[0]["brand_id"] == store.brands.by_name("Coca-Cola")["id"]
    assert store.import_dataset(root)["images_added"] == 0          # idempotent
    assert (root / "Coca-Cola" / "Coca-Cola_0.txt").read_text() == "0 0.25 0.4 0.3 0.4\n"  # untouched


def test_validation_report(tmp_path):
    root = make_dataset(tmp_path / "data")
    (root / "Pepsi" / "Pepsi_0.txt").write_text("5 0.5 0.5 1.4 0.2\nbad line\n")
    report = validate_folder(root, num_classes=2)
    s = report["summary"]
    assert s["empty_labels"] == 1 and s["bad_class_ids"] == 1 and s["bad_bbox"] == 1
    assert s["malformed_lines"] == 1 and s["missing_labels"] == 3


def test_duplicates_found_by_content(store, tmp_path):
    root = make_dataset(tmp_path / "data")
    import shutil
    shutil.copy2(root / "Pepsi" / "Pepsi_0.jpg", root / "Pepsi" / "copy.jpg")
    store.import_dataset(root)
    assert any(len(group) == 2 for group in find_duplicates(store.images()))


# ------------------------------------------------- annotations / locks
def test_ai_rerun_never_replaces_manual_or_approved(store, tmp_path):
    store.import_dataset(make_dataset(tmp_path / "data"))
    image = store.images()[0]
    manual = store.add_annotation(image["id"], "brand_symbol", "bbox", [0.1, 0.1, 0.3, 0.3], source="manual")
    store.replace_ai_annotations(image["id"], [{"category": "brand_name", "shape": "bbox",
                                                "coords": [0.5, 0.5, 0.7, 0.6], "confidence": 0.9}])
    ai = store.annotations(image["id"], source="ai")[0]
    store.set_status([ai["id"]], "approved")
    store.replace_ai_annotations(image["id"], [])          # new AI run with no results
    ids = {a["id"] for a in store.annotations(image["id"])}
    assert manual in ids and ai["id"] in ids               # both kept (manual / approved = locked)
    assert store.image(image["id"])["status"] in ("annotated", "reviewed")


def test_invalid_coordinates_rejected(store, tmp_path):
    store.import_dataset(make_dataset(tmp_path / "data"))
    image = store.images()[0]
    with pytest.raises(ValueError):
        store.add_annotation(image["id"], "packaging", "bbox", [0.5, 0.5, 0.4, 0.9])
    with pytest.raises(ValueError):
        store.add_annotation(image["id"], "packaging", "polygon", [[0.1, 0.1], [1.2, 0.1], [0.5, 0.5]])


# --------------------------------------------------------------- volume
@pytest.mark.parametrize("text,ml", [("330 ml", 330), ("1.5L", 1500), ("75cl", 750), ("500ML", 500),
                                     ("2 Ltr", 2000), ("12 fl oz", 355), ("1,5 l", 1500)])
def test_volume_parsing(text, ml):
    assert parse_volume(text)["ml"] == ml


def test_volume_rejects_unrealistic_values():
    assert parse_volume("Est. 1873") is None
    assert parse_volume("10 l") is None and parse_volume("5 ml") is None


# --------------------------------------------------------------- export
def _annotated_store(store, tmp_path):
    store.import_dataset(make_dataset(tmp_path / "data"))
    coke = store.brands.by_name("Coca-Cola")["id"]
    for image in store.images():
        store.add_annotation(image["id"], "brand_symbol", "polygon",
                             [[0.1, 0.2], [0.4, 0.2], [0.4, 0.6], [0.1, 0.6]], brand_id=coke, source="manual")
        store.add_annotation(image["id"], "packaging", "bbox", [0.05, 0.05, 0.95, 0.95],
                             packaging="aluminium_can", volume_ml=330, source="manual")
    return coke


def test_yolo_detect_and_seg_exports(store, tmp_path):
    _annotated_store(store, tmp_path)
    det = export.export(store, tmp_path / "det", "yolo_detect", scheme="category")
    label = next((tmp_path / "det" / "labels").rglob("*.txt")).read_text().splitlines()
    cls, *vals = label[0].split()
    assert len(vals) == 4 and all(0 <= float(v) <= 1 for v in vals)
    assert "names:" in (tmp_path / "det" / "data.yaml").read_text()
    assert det["images"] == 6
    export.export(store, tmp_path / "seg", "yolo_seg", scheme="brand")
    line = next((tmp_path / "seg" / "labels").rglob("*.txt")).read_text().splitlines()[0].split()
    assert (len(line) - 1) % 2 == 0 and len(line) - 1 >= 6
    class_map = json.loads((tmp_path / "seg" / "class_map.json").read_text())
    assert class_map[0]["brand_code"] == "001"


def test_json_and_csv_exports_have_required_fields(store, tmp_path):
    _annotated_store(store, tmp_path)
    export.export(store, tmp_path / "j", "json")
    data = json.loads((tmp_path / "j" / "annotations.json").read_text())
    ann = data["images"][0]["annotations"][0]
    for key in ("brand_id", "brand_name", "annotation_type", "packaging_type", "volume_ml",
                "confidence", "source", "approval_status", "polygon_normalized"):
        assert key in ann
    export.export(store, tmp_path / "c", "csv")
    assert "approval_status" in (tmp_path / "c" / "annotations.csv").read_text(encoding="utf-8-sig")


# --------------------------------------------------------------- metrics
def test_evaluation_uses_only_reviewed_ground_truth(store, tmp_path):
    store.import_dataset(make_dataset(tmp_path / "data"))
    store.delete_annotations([a["id"] for a in store.annotations(source="imported")])
    images = store.images()
    coke = store.brands.by_name("Coca-Cola")["id"]
    pepsi = store.brands.by_name("Pepsi")["id"]
    # image 0: AI correct (approved), image 1: AI wrong place (rejected) + manual truth
    store.replace_ai_annotations(images[0]["id"], [{"category": "brand_symbol", "shape": "bbox",
        "coords": [0.1, 0.1, 0.4, 0.4], "brand_id": coke, "confidence": 0.9}])
    store.set_status([a["id"] for a in store.annotations(images[0]["id"], source="ai")], "approved")
    store.replace_ai_annotations(images[1]["id"], [{"category": "brand_symbol", "shape": "bbox",
        "coords": [0.6, 0.6, 0.9, 0.9], "brand_id": pepsi, "confidence": 0.8}])
    store.set_status([a["id"] for a in store.annotations(images[1]["id"], source="ai")], "rejected")
    store.add_annotation(images[1]["id"], "brand_symbol", "bbox", [0.1, 0.1, 0.4, 0.4], brand_id=coke)
    # image 2: still pending -> must be excluded
    store.replace_ai_annotations(images[2]["id"], [{"category": "brand_symbol", "shape": "bbox",
        "coords": [0.1, 0.1, 0.4, 0.4], "brand_id": coke, "confidence": 0.7}])
    result = evaluation.evaluate(store)
    sym = result["detection"]["brand_symbol"]
    assert result["images_evaluated"] == 2
    assert (sym["tp"], sym["fp"], sym["fn"]) == (1, 1, 1)
    assert sym["precision"] == 0.5 and sym["recall"] == 0.5
    assert result["classification"]["accuracy"] == 1.0


def test_metric_helpers():
    assert evaluation.box_iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert evaluation.cer("Heineker", "Heineken") == pytest.approx(1 / 8)
    assert evaluation.wer("coca cola", "coca-cola zero") == 1.0
    assert evaluation.average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(0.8333, 1e-3)
    iou, dice = evaluation.mask_iou_dice({"shape": "bbox", "coords": [0, 0, 0.5, 1]},
                                         {"shape": "bbox", "coords": [0, 0, 1, 1]})
    assert iou == pytest.approx(0.5, abs=0.01) and dice == pytest.approx(0.667, abs=0.01)
