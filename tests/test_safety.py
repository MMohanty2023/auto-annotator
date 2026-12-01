"""Tests for the file-safety layer and safe dataset operations."""

import json
from pathlib import Path

import pytest

from beviq.core import dataset_ops, safety
from beviq.core.safety import SafetySession, restore_session


@pytest.fixture
def ws(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("BEVIQ_WORKSPACE", str(workspace))
    monkeypatch.setattr(safety, "_edit_session", None)
    return workspace


def make_dataset(root: Path):
    brand = root / "Coca-Cola"
    brand.mkdir(parents=True)
    (brand / "a.jpg").write_bytes(b"jpg-a")
    (brand / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (brand / "b.png").write_bytes(b"png-b")
    (brand / "b.txt").write_text("")                 # valid negative
    (brand / "c.webp").write_bytes(b"webp-c")         # unlabeled image
    (brand / "orphan.txt").write_text("0 0.1 0.1 0.1 0.1\n")
    (brand / "notes.json").write_text("{}")
    other = root / "Pepsi"
    other.mkdir()
    (other / "x.jpg").write_bytes(b"jpg-x")
    (other / "x.txt").write_text("5 0.5 0.5 0.3 0.3\n9 0.2 0.2 0.1 0.1\n")
    return brand, other


def test_write_text_backs_up_and_restores(tmp_path, ws):
    target = tmp_path / "label.txt"
    target.write_text("original\n")
    session = SafetySession("edit")
    assert session.write_text(target, "changed\n")
    assert session.write_text(target, "changed twice\n")
    session.finish()
    assert target.read_text() == "changed twice\n"
    manifest = json.loads(session.manifest_path.read_text())
    assert [e["action"] for e in manifest["entries"]] == ["backup", "modified", "modified"]
    result = restore_session(session.manifest_path)
    assert target.read_text() == "original\n"
    assert result["restored"] == [str(target)]
    # The restore is itself restorable.
    restore_session(result["restore_manifest"])
    assert target.read_text() == "changed twice\n"


def test_created_file_is_removed_on_restore_but_not_if_edited(tmp_path, ws):
    fresh = tmp_path / "new.txt"
    session = SafetySession("create")
    session.write_text(fresh, "generated\n")
    session.finish()
    fresh.write_text("hand edited\n")
    result = restore_session(session.manifest_path)
    assert fresh.exists() and result["skipped"]


def test_dry_run_touches_nothing(tmp_path, ws):
    target = tmp_path / "keep.txt"
    target.write_text("keep\n")
    session = SafetySession("dry", dry_run=True)
    session.write_text(target, "x")
    session.delete(target)
    session.quarantine(target)
    session.finish()
    assert target.read_text() == "keep\n"
    assert not ws.exists()
    assert session.summary()["deleted"] == 1


def test_cleanup_plan_never_deletes_and_quarantine_is_reversible(tmp_path, ws):
    brand, _ = make_dataset(tmp_path / "data")
    plan = dataset_ops.plan_cleanup(tmp_path / "data")
    cats = {k: sorted(Path(p).name for p in v) for k, v in plan["categories"].items()}
    assert cats["unsupported_files"] == ["notes.json"]
    assert cats["orphan_labels"] == ["orphan.txt"]
    assert cats["empty_labels"] == ["b.txt"]
    assert cats["unlabeled_images"] == ["c.webp"]      # .webp is a real image, not "unsupported"
    assert (brand / "c.webp").exists()                 # planning is read-only

    session = SafetySession("cleanup")
    dataset_ops.apply_cleanup(plan, ["unsupported_files", "unlabeled_images"], session)
    assert not (brand / "notes.json").exists() and not (brand / "c.webp").exists()
    assert (brand / "b.txt").exists() and (brand / "b.png").exists()
    assert list((ws / "quarantine").rglob("c.webp"))
    restore_session(session.manifest_path)
    assert (brand / "notes.json").exists() and (brand / "c.webp").read_bytes() == b"webp-c"


def test_rename_keeps_extensions_and_labels_and_restores(tmp_path, ws):
    brand, _ = make_dataset(tmp_path / "data")
    plan = dataset_ops.plan_rename(tmp_path / "data")
    assert not plan["problems"]
    session = SafetySession("rename")
    dataset_ops.apply_rename(plan, session)
    names = sorted(p.name for p in brand.iterdir())
    assert "Coca-Cola_0.jpg" in names and "Coca-Cola_0.txt" in names
    assert "Coca-Cola_1.png" in names                    # PNG stays PNG
    assert (brand / "Coca-Cola_1.png").read_bytes() == b"png-b"
    assert (brand / "Coca-Cola_0.txt").read_text() == "0 0.5 0.5 0.2 0.2\n"
    restore_session(session.manifest_path)
    assert (brand / "a.jpg").exists() and (brand / "b.png").exists() and (brand / "a.txt").exists()


def test_rename_skips_folders_with_ambiguous_stems(tmp_path, ws):
    folder = tmp_path / "data" / "Fanta"
    folder.mkdir(parents=True)
    (folder / "img.jpg").write_bytes(b"1")
    (folder / "img.png").write_bytes(b"2")
    plan = dataset_ops.plan_rename(tmp_path / "data")
    assert plan["renames"] == [] and "several images share a name" in plan["problems"][0]


def test_class_sync_backs_up_and_warns_on_multi_class(tmp_path, ws):
    root = tmp_path / "data"
    brand, other = make_dataset(root)
    classes = tmp_path / "classes.txt"
    classes.write_text("Pepsi\nCoca-Cola\n")
    plan = dataset_ops.plan_class_sync(root, classes)
    assert str(other / "x.txt") in plan["multi_class_files"]
    session = SafetySession("sync")
    dataset_ops.apply_class_sync(plan, session)
    assert (brand / "a.txt").read_text() == "1 0.5 0.5 0.2 0.2\n"
    assert (other / "x.txt").read_text().splitlines()[1].startswith("0 ")
    restore_session(session.manifest_path)
    assert (brand / "a.txt").read_text() == "0 0.5 0.5 0.2 0.2\n"
    assert (other / "x.txt").read_text().startswith("5 ")
    assert not (brand / "classes.txt").exists()


def test_folder_transfer_never_overwrites(tmp_path, ws):
    root = tmp_path / "data"
    make_dataset(root)
    dest = tmp_path / "dest"
    (dest / "Pepsi").mkdir(parents=True)
    plan = dataset_ops.plan_folder_transfer(root, dest, ["Coca-Cola", "Pepsi", "Missing"])
    assert plan["conflicts"] == ["Pepsi"] and plan["missing"] == ["Missing"]
    session = SafetySession("transfer")
    result = dataset_ops.apply_folder_transfer(plan, "move", session)
    assert result["done"] == 1 and not (root / "Coca-Cola").exists()
    restore_session(session.manifest_path)
    assert (root / "Coca-Cola" / "a.jpg").exists()


def test_safe_label_helpers_back_up_before_delete(tmp_path, ws):
    label = tmp_path / "img.txt"
    label.write_text("0 0.5 0.5 0.1 0.1\n")
    assert safety.safe_remove_label(label)
    assert not label.exists()
    manifest = safety.edit_session().manifest_path
    restore_session(manifest)
    assert label.read_text() == "0 0.5 0.5 0.1 0.1\n"
