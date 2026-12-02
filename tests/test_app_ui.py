"""Smoke test of the BevIQ window: pages open, import, editor save, review, export (no AI)."""

import os

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("BEVIQ_WORKSPACE", str(tmp_path / "ws"))
    from PyQt5.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    from beviq.data.db import Database
    from beviq.data.store import AnnotationStore
    from beviq.ui.main_window import MainWindow
    data = tmp_path / "data" / "Pepsi"
    data.mkdir(parents=True)
    for i in range(2):
        cv2.imwrite(str(data / f"p{i}.jpg"), np.full((120, 160, 3), 90 + 40 * i, np.uint8))
    store = AnnotationStore(Database(tmp_path / "ws" / "beviq.db"))
    store.import_dataset(tmp_path / "data")
    w = MainWindow(store)
    yield app, w, store, tmp_path
    w.close()


def test_pages_editor_review_export(window):
    app, w, store, tmp_path = window
    for i in range(w.nav.count()):
        w.nav.setCurrentRow(i)
        app.processEvents()
    image = store.images()[0]
    w.open_in_editor(image["id"])
    editor = w.manual
    editor.add_shape("bbox", [10, 10, 80, 60])
    editor.add_shape("polygon", [[20, 20], [100, 25], [60, 90]])
    editor.undo()
    editor.redo()
    assert editor.save()
    anns = store.annotations(image["id"])
    assert {a["shape"] for a in anns} == {"bbox", "polygon"}
    assert all(a["source"] == "manual" and a["locked"] for a in anns)

    w.nav.setCurrentRow(11)
    w.review.status.setCurrentText("all")
    app.processEvents()
    assert w.review.table.rowCount() == 2

    w.nav.setCurrentRow(12)
    w.export.out.setText(str(tmp_path / "exp"))
    w.export._export()
    assert '"annotations": 2' in w.export.result.toPlainText()
