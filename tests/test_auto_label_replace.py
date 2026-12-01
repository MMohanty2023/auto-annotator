"""Earlier auto-generated labels may be replaced only while still unedited."""

import hashlib
import json

from annotation_core import _label_sha256, find_unedited_auto_labels


def test_label_hash_ignores_windows_line_endings(tmp_path):
    label = tmp_path / "a.txt"
    label.write_bytes(b"0 0.5 0.5 0.2 0.2\r\n")
    assert _label_sha256(label) == hashlib.sha256(b"0 0.5 0.5 0.2 0.2\n").hexdigest()


def test_only_unedited_auto_labels_are_replaceable(tmp_path):
    brand = tmp_path / "Bacardi"
    brand.mkdir()
    reports = tmp_path / "reports"
    reports.mkdir()
    text = "0 0.5 0.5 0.2 0.2\n"
    for name in ("a.txt", "b.txt"):
        (brand / name).write_bytes(text.replace("\n", "\r\n").encode())
    (brand / "manual.txt").write_text(text)
    manifest = {
        "brand_folder": str(brand),
        "generated": [
            {"label_path": str(brand / n), "sha256": hashlib.sha256(text.encode()).hexdigest()}
            for n in ("a.txt", "b.txt")
        ],
    }
    (reports / "run.undo.json").write_text(json.dumps(manifest))
    (brand / "b.txt").write_text("0 0.1 0.1 0.1 0.1\n")          # user edited b
    found = find_unedited_auto_labels(brand, reports)
    names = sorted(key.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for key in found)
    assert names == ["a.txt"]
