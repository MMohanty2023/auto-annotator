"""Recursive dataset folder scanner with flexible sampling and selection modes."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import SUPPORTED_IMAGE_EXTENSIONS

SELECTION_MODES = [
    "Entire dataset",
    "Selected folders",
    "Selected brands",
    "Random images",
    "First 10 images per folder",
    "Random 10 images per folder",
    "25 images per folder",
    "50 images per folder",
    "Custom number of images per folder",
    "All images in a folder",
]


def scan_dataset_folder(root_dir: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Recursively scan root_dir for supported images across single, nested,
    brand-wise, or mixed folder structures.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    records: List[Dict[str, Any]] = []
    folders_seen = set()
    brands_seen = set()

    for dirpath, _, filenames in os.walk(root):
        dp = Path(dirpath)
        rel_folder = str(dp.relative_to(root))
        if rel_folder == ".":
            rel_folder = root.name
            folder_name = root.name
        else:
            folder_name = dp.name

        for fname in sorted(filenames):
            ext = Path(fname).suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                continue
            fpath = dp / fname
            folders_seen.add(rel_folder)
            brands_seen.add(folder_name)
            try:
                size_bytes = fpath.stat().st_size
            except OSError:
                size_bytes = 0
            records.append({
                "image_name": fname,
                "image_stem": Path(fname).stem,
                "image_path": str(fpath),
                "relative_path": str(fpath.relative_to(root)),
                "folder_name": folder_name,
                "relative_folder": rel_folder,
                "brand_guess": folder_name if dp != root else "",
                "extension": ext,
                "file_size_bytes": size_bytes,
            })

    summary = {
        "root_dir": str(root),
        "dataset_name": root.name,
        "total_images": len(records),
        "folder_count": len(folders_seen),
        "folders": sorted(folders_seen),
        "brands": sorted(b for b in brands_seen if b),
    }
    return records, summary


def apply_selection_mode(
    records: List[Dict[str, Any]],
    mode: str = "Entire dataset",
    selected_folders: Optional[List[str]] = None,
    selected_brands: Optional[List[str]] = None,
    custom_n: int = 10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Filter/sample scanned records according to the chosen testing mode.
    Returns (selected_records, skipped_records).
    """
    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []

    if mode == "Entire dataset":
        selected = list(records)
    elif mode == "Selected folders" or mode == "All images in a folder":
        allowed = set(selected_folders or [])
        selected = [r for r in records if r["relative_folder"] in allowed or r["folder_name"] in allowed]
    elif mode == "Selected brands":
        allowed = {b.lower() for b in (selected_brands or [])}
        selected = [r for r in records if r["brand_guess"].lower() in allowed or r["folder_name"].lower() in allowed]
    elif mode == "Random images":
        n = max(1, min(int(custom_n), len(records))) if records else 0
        selected = rng.sample(records, n) if n > 0 else []
    elif mode in {
        "First 10 images per folder",
        "Random 10 images per folder",
        "25 images per folder",
        "50 images per folder",
        "Custom number of images per folder",
    }:
        if mode == "First 10 images per folder":
            per_folder = 10
            use_random = False
        elif mode == "Random 10 images per folder":
            per_folder = 10
            use_random = True
        elif mode == "25 images per folder":
            per_folder = 25
            use_random = False
        elif mode == "50 images per folder":
            per_folder = 50
            use_random = False
        else:
            per_folder = max(1, int(custom_n))
            use_random = False

        by_folder: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            by_folder.setdefault(r["relative_folder"], []).append(r)
        for folder in sorted(by_folder):
            items = by_folder[folder]
            if use_random:
                k = min(per_folder, len(items))
                selected.extend(rng.sample(items, k))
            else:
                selected.extend(items[:per_folder])
    else:
        selected = list(records)

    selected_paths = {r["image_path"] for r in selected}
    skipped = [r for r in records if r["image_path"] not in selected_paths]
    return selected, skipped
