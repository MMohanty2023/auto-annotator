"""Dataset maintenance operations, split into a read-only *plan* and a safe *apply*.

These replace the original destructive pipeline buttons:

* Clean Dataset   - reports problems; applying *quarantines* (never deletes);
                    empty labels are valid YOLO negatives and are only reported.
* Smart Renaming  - keeps each file's real extension, refuses collisions and
                    rolls back automatically if anything fails part-way.
* Sync Class IDs  - backs up every label and classes.txt before rewriting and
                    warns when files contain several class IDs.
* Folder Transfer - copy by default; never overwrites a destination.

Every ``apply_*`` function takes a :class:`~beviq.core.safety.SafetySession`,
so each run is logged and can be undone with ``restore_session``.
"""

from __future__ import annotations

import csv
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .image_io import IMAGE_EXTENSIONS
from .safety import SafetySession, restore_session
from .settings import workspace_dir

CLASSES_FILE = "classes.txt"


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def brand_dirs(root: str | Path) -> List[Path]:
    root = Path(root)
    return sorted((d for d in root.iterdir()
                   if d.is_dir() and not d.name.startswith((".", "_"))),
                  key=lambda d: d.name.lower())


def _is_label(path: Path) -> bool:
    return path.suffix.lower() == ".txt" and path.name.lower() != CLASSES_FILE


def write_plan_report(name: str, rows: Iterable[Dict[str, Any]],
                      workspace: str | Path | None = None) -> Path:
    """Write a CSV listing every file an operation would touch."""
    rows = list(rows)
    folder = Path(workspace or workspace_dir()) / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    path = folder / f"{datetime.now():%Y%m%d_%H%M%S}_{name}_plan.csv"
    fields = sorted({key for row in rows for key in row}) or ["path"]
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


# ------------------------------------------------------------------ cleanup
CLEANUP_CATEGORIES = {
    "unsupported_files": "Files that are neither images nor labels",
    "orphan_labels": "Label files without a matching image",
    "empty_labels": "Empty label files (valid YOLO negatives - usually keep)",
    "unlabeled_images": "Images without a label, in folders that have labels",
}


def plan_cleanup(root: str | Path) -> Dict[str, Any]:
    categories: Dict[str, List[str]] = {key: [] for key in CLEANUP_CATEGORIES}
    folders = brand_dirs(root)
    for folder in folders:
        files = [f for f in folder.iterdir() if f.is_file()]
        image_stems = {f.stem for f in files if f.suffix.lower() in IMAGE_EXTENSIONS}
        labels = {f.stem: f for f in files if _is_label(f)}
        for f in files:
            ext = f.suffix.lower()
            if ext not in IMAGE_EXTENSIONS and ext != ".txt":
                categories["unsupported_files"].append(str(f))
        for stem, label in labels.items():
            if stem not in image_stems:
                categories["orphan_labels"].append(str(label))
            elif label.stat().st_size == 0:
                categories["empty_labels"].append(str(label))
        if labels:
            for f in files:
                if f.suffix.lower() in IMAGE_EXTENSIONS and f.stem not in labels:
                    categories["unlabeled_images"].append(str(f))
    return {"root": str(root), "folders": len(folders), "categories": categories}


def apply_cleanup(plan: Dict[str, Any], selected: Sequence[str],
                  session: SafetySession) -> Dict[str, int]:
    counts = {}
    for category in selected:
        moved = 0
        for path in plan["categories"].get(category, []):
            if session.quarantine(path) is not None:
                moved += 1
        counts[category] = moved
    session.finish()
    return counts


# ------------------------------------------------------------------- rename
def plan_rename(root: str | Path) -> Dict[str, Any]:
    renames: List[Dict[str, str]] = []
    problems: List[str] = []
    for folder in brand_dirs(root):
        files = [f for f in folder.iterdir() if f.is_file()]
        images = sorted((f for f in files if f.suffix.lower() in IMAGE_EXTENSIONS),
                        key=_natural_key)
        labels = {f.stem: f for f in files if _is_label(f)}
        stems: Dict[str, int] = {}
        for image in images:
            stems[image.stem.lower()] = stems.get(image.stem.lower(), 0) + 1
        duplicates = [s for s, n in stems.items() if n > 1]
        if duplicates:
            problems.append(f"{folder.name}: skipped - several images share a name "
                            f"({', '.join(duplicates[:5])}), so their labels are ambiguous")
            continue
        folder_ops = []
        for index, image in enumerate(images):
            target = folder / f"{folder.name}_{index}{image.suffix.lower()}"
            folder_ops.append((image, target))
            label = labels.get(image.stem)
            if label is not None:
                folder_ops.append((label, folder / f"{folder.name}_{index}.txt"))
        sources = {str(src).lower() for src, _ in folder_ops}
        collisions = [dst for src, dst in folder_ops
                      if dst.exists() and str(dst).lower() not in sources]
        if collisions:
            problems.append(f"{folder.name}: skipped - target names already used by other "
                            f"files ({', '.join(c.name for c in collisions[:5])})")
            continue
        for src, dst in folder_ops:
            if src.name != dst.name:
                renames.append({"folder": folder.name, "path": str(src), "dest": str(dst)})
    return {"root": str(root), "renames": renames, "problems": problems}


def apply_rename(plan: Dict[str, Any], session: SafetySession) -> int:
    """Two-phase rename (via temp names). Rolls back automatically on error."""
    temps = []
    try:
        for op in plan["renames"]:
            src = Path(op["path"])
            tmp = src.with_name(f".beviq_tmp_{uuid.uuid4().hex[:10]}{src.suffix}")
            session.rename(src, tmp)
            temps.append((tmp, Path(op["dest"])))
        for tmp, dst in temps:
            session.rename(tmp, dst)
    except Exception:
        session.finish()
        if not session.dry_run:
            restore_session(session.manifest_path, workspace=session.workspace)
        raise
    session.finish()
    return len(plan["renames"])


# --------------------------------------------------------------- class sync
def read_class_list(classes_file: str | Path) -> List[str]:
    lines = Path(classes_file).read_text(encoding="utf-8-sig").splitlines()
    return [line.strip() for line in lines if line.strip()]


def plan_class_sync(root: str | Path, classes_file: str | Path) -> Dict[str, Any]:
    names = read_class_list(classes_file)
    reference_text = "\n".join(names) + "\n"
    changes: List[Dict[str, Any]] = []
    classes_updates: List[str] = []
    multi_class: List[str] = []
    unmatched: List[str] = []
    for folder in brand_dirs(root):
        if folder.name not in names:
            unmatched.append(folder.name)
            continue
        new_id = str(names.index(folder.name))
        classes_path = folder / CLASSES_FILE
        if not classes_path.is_file() or classes_path.read_text(encoding="utf-8-sig") != reference_text:
            classes_updates.append(str(classes_path))
        for label in sorted(folder.glob("*.txt")):
            if not _is_label(label):
                continue
            lines = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines()]
            lines = [parts for parts in lines if parts]
            if len({parts[0] for parts in lines}) > 1:
                multi_class.append(str(label))
            if any(parts[0] != new_id for parts in lines):
                text = "".join(" ".join([new_id] + parts[1:]) + "\n" for parts in lines)
                changes.append({"path": str(label), "text": text, "new_id": new_id})
    return {"root": str(root), "classes_file": str(classes_file), "reference_text": reference_text,
            "changes": changes, "classes_updates": classes_updates,
            "multi_class_files": multi_class, "unmatched": unmatched}


def apply_class_sync(plan: Dict[str, Any], session: SafetySession) -> Dict[str, int]:
    for change in plan["changes"]:
        session.write_text(change["path"], change["text"])
    for path in plan["classes_updates"]:
        session.write_text(path, plan["reference_text"])
    if plan["unmatched"]:
        session.write_text(Path(plan["root"]) / "unmatched_folders.txt",
                           "\n".join(plan["unmatched"]) + "\n")
    session.finish()
    return {"labels": len(plan["changes"]), "classes_files": len(plan["classes_updates"])}


# ---------------------------------------------------------- folder transfer
def plan_folder_transfer(source_root: str | Path, dest_root: str | Path,
                         brands: Iterable[str]) -> Dict[str, Any]:
    ops, missing, conflicts = [], [], []
    for brand in [b.strip() for b in brands if b and b.strip()]:
        src, dst = Path(source_root) / brand, Path(dest_root) / brand
        if not src.is_dir():
            missing.append(brand)
        elif dst.exists():
            conflicts.append(brand)
        else:
            ops.append({"brand": brand, "path": str(src), "dest": str(dst)})
    return {"ops": ops, "missing": missing, "conflicts": conflicts,
            "dest_root": str(dest_root)}


def apply_folder_transfer(plan: Dict[str, Any], mode: str,
                          session: SafetySession) -> Dict[str, Any]:
    if mode not in {"copy", "move"}:
        raise ValueError("mode must be 'copy' or 'move'")
    if not session.dry_run:
        Path(plan["dest_root"]).mkdir(parents=True, exist_ok=True)
    done, errors = 0, []
    for op in plan["ops"]:
        try:
            if mode == "move":
                session.move_tree(op["path"], op["dest"])
            else:
                session.copy_tree(op["path"], op["dest"])
            done += 1
        except OSError as error:
            errors.append(f"{op['brand']}: {error}")
    session.finish()
    return {"done": done, "errors": errors}


__all__ = [
    "CLEANUP_CATEGORIES", "brand_dirs", "plan_cleanup", "apply_cleanup",
    "plan_rename", "apply_rename", "read_class_list", "plan_class_sync",
    "apply_class_sync", "plan_folder_transfer", "apply_folder_transfer",
    "write_plan_report",
]
