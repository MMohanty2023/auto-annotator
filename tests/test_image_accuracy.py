"""Image Accuracy: per-image statuses, detection metrics, ground-truth reading."""

import cv2
import numpy as np
import pytest

from beviq.image_accuracy import Options, evaluate_image, ground_truth, iou, summarize

MODEL = {"coke", "pepsi"}


def P(cls, box, conf=0.9, cid=0):
    return {"class": cls, "class_id": cid, "confidence": conf, "box": box}


def T(brand, boxes):
    return {"brand": brand, "boxes": [{"brand": brand, "box": b} for b in boxes], "has_label": bool(boxes)}


def test_statuses():
    gt = [10, 10, 50, 50]
    assert evaluate_image([P("Coke", [12, 11, 49, 52])], T("Coke", [gt]), 0.5, MODEL)["status"] == "Correct"
    r = evaluate_image([P("Coke", [100, 100, 140, 140])], T("Coke", [gt]), 0.5, MODEL)
    assert r["status"] == "Brand correct, location wrong" and len(r["fp"]) == 1 and len(r["fn"]) == 1
    r = evaluate_image([P("Pepsi", [10, 10, 50, 50])], T("Coke", [gt]), 0.5, MODEL)
    assert r["status"] == "Wrong brand (object found)" and r["located_wrong_brand"]
    assert evaluate_image([], T("Coke", [gt]), 0.5, MODEL)["status"] == "Missed (no detection)"
    r = evaluate_image([P("Coke", gt), P("Coke", [200, 200, 240, 240], 0.4)], T("Coke", [gt]), 0.5, MODEL)
    assert r["status"] == "Partially correct" and len(r["tp"]) == 1 and len(r["fp"]) == 1
    assert evaluate_image([P("Coke", gt)], T("Sprite", [gt]), 0.5, MODEL)["status"] == \
        "False detection (brand not in model)"
    assert evaluate_image([], T("Sprite", []), 0.5, MODEL)["status"] == "Correct rejection (brand not in model)"
    assert evaluate_image([P("Coke", gt)], T("Coke", []), 0.5, MODEL)["status"] == "Correct"   # recognition only
    assert evaluate_image([P("Pepsi", gt)], T("Coke", []), 0.5, MODEL)["status"] == "Wrong brand"


def test_summary_metrics():
    gt = [10, 10, 50, 50]
    results = [
        evaluate_image([P("Coke", [10, 10, 50, 50], 0.9)], T("Coke", [gt]), 0.5, MODEL),         # TP
        evaluate_image([P("Coke", [100, 100, 140, 140], 0.6)], T("Coke", [gt]), 0.5, MODEL),     # FP + FN
        evaluate_image([], T("Pepsi", [gt]), 0.5, MODEL),                                         # FN (missed)
        evaluate_image([P("Pepsi", gt, 0.5)], T("Sprite", []), 0.5, MODEL),                       # untrained FP
    ]
    for r in results:
        r["preds"] = [r["top"]] if r["top"] else []
    s = summarize(results, Options())
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 2)
    assert s["detection_precision"] == 0.5 and s["detection_recall"] == pytest.approx(1 / 3)
    assert s["f1"] == pytest.approx(0.4) and s["detection_accuracy"] == 0.25
    assert s["recognition_accuracy"] == pytest.approx(2 / 3)          # 2 of 3 trained images: top brand right
    assert s["brand_correct_location_wrong"] == 1 and s["false_detections_untrained"] == 1
    assert s["mean_iou"] == 1.0 and s["missed_detections"] == 1 + 2


def test_ground_truth_from_label_and_classes(tmp_path):
    folder = tmp_path / "Coke"
    folder.mkdir()
    img = folder / "Coke__1.jpg"
    cv2.imwrite(str(img), np.zeros((100, 200, 3), np.uint8))
    img.with_suffix(".txt").write_text("1 0.5 0.5 0.2 0.4\n")
    (tmp_path / "classes.txt").write_text("Pepsi\nCoke\n")
    g = ground_truth(img, tmp_path, 200, 100, Options(), ["Pepsi", "Coke"])
    assert g["brand"] == "Coke" and g["brand_source"] == "label"
    assert g["boxes"][0]["box"] == pytest.approx([80, 30, 120, 70])
    g = ground_truth(img, tmp_path, 200, 100, Options(brand_source="folder"), [])
    assert g["brand"] == "Coke" and g["boxes"][0]["brand"] == "Coke"
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
