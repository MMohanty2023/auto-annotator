"""Excel/CSV Ground Truth loader, column auto-mapper, and multi-strategy image matcher."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from rapidfuzz import fuzz

CANONICAL_FIELDS = [
    "image_name",
    "image_id",
    "image_path",
    "brand_name",
    "brand_id",
    "supplier_name",
    "category",
    "product_name",
    "logo_name",
    "symbol",
    "correct_annotation",
    "image_url",
    "expected_result",
]

COLUMN_SYNONYMS: Dict[str, List[str]] = {
    "image_name": ["image name", "image", "filename", "file_name", "img_name", "file"],
    "image_id": ["image id", "image_id", "img_id", "id"],
    "image_path": ["image path", "image_path", "path", "filepath", "full_path"],
    "brand_name": ["brand name", "brand", "true_bottle", "actual_brand", "brand_name", "label", "expected_brand"],
    "brand_id": ["brand id", "brand_id", "class_id", "true_class_id"],
    "supplier_name": ["supplier name", "supplier", "vendor", "manufacturer"],
    "category": ["category", "product_category", "drink_category", "type"],
    "product_name": ["product name", "product", "sku_name"],
    "logo_name": ["logo name", "logo", "expected_logo"],
    "symbol": ["symbol", "symbol_name", "expected_symbol"],
    "correct_annotation": ["correct annotation", "correct_annotation", "verified", "ground_truth"],
    "image_url": ["image url", "image_url", "url"],
    "expected_result": ["expected result", "expected_result", "expected"],
}


def load_ground_truth_file(file_path_or_buffer, filename: str = "") -> pd.DataFrame:
    """Load an Excel or CSV Ground Truth reference sheet into a DataFrame."""
    name = filename or str(file_path_or_buffer)
    if name.lower().endswith(".csv"):
        return pd.read_csv(file_path_or_buffer)
    return pd.read_excel(file_path_or_buffer)


def auto_detect_column_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    """Automatically map sheet columns to canonical Ground Truth fields."""
    norm_cols = {str(c).strip().lower().replace("_", " "): str(c) for c in columns}
    raw_cols = {str(c).strip().lower(): str(c) for c in columns}
    mapping: Dict[str, Optional[str]] = {}
    for field in CANONICAL_FIELDS:
        matched = None
        for syn in COLUMN_SYNONYMS.get(field, []):
            syn_norm = syn.replace("_", " ")
            if syn in raw_cols:
                matched = raw_cols[syn]
                break
            if syn_norm in norm_cols:
                matched = norm_cols[syn_norm]
                break
        mapping[field] = matched
    return mapping


def _clean_val(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()


def match_dataset_with_ground_truth(
    image_records: List[Dict[str, Any]],
    gt_df: Optional[pd.DataFrame],
    mapping: Dict[str, Optional[str]],
    use_fuzzy_fallback: bool = True,
    fuzzy_threshold: int = 85,
    treat_all_matched_as_verified: bool = True,
) -> List[Dict[str, Any]]:
    """
    Match each dataset image against the Ground Truth DataFrame.
    Priority:
      1. Exact image_path
      2. Exact image_name (filename)
      3. image_id (vs image stem)
      4. brand_id
      5. brand_name (vs folder/brand_guess)
      6. Secondary fuzzy matching (marked uncertain for manual confirmation)
    Never invents a brand name if missing; marks GROUND TRUTH MISSING.
    """
    if gt_df is None or gt_df.empty:
        out = []
        for rec in image_records:
            item = dict(rec)
            item.update({
                "actual_brand": "",
                "actual_brand_id": "",
                "actual_category": "",
                "actual_logo": "",
                "actual_symbol": "",
                "supplier_name": "",
                "gt_status": "GROUND TRUTH MISSING",
                "gt_match_type": "none",
                "gt_match_confidence": 0.0,
                "gt_verified": False,
                "gt_needs_confirmation": False,
            })
            out.append(item)
        return out

    # Build lookup indices
    by_path: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}
    by_stem: Dict[str, Dict[str, Any]] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    by_brand_id: Dict[str, Dict[str, Any]] = {}
    by_brand_name: Dict[str, Dict[str, Any]] = {}
    all_gt_rows: List[Dict[str, Any]] = []

    for _, row in gt_df.iterrows():
        rec = {field: _clean_val(row[col]) if col and col in row else "" for field, col in mapping.items()}
        all_gt_rows.append(rec)
        if rec["image_path"]:
            by_path[os.path.normcase(rec["image_path"])] = rec
            by_name.setdefault(Path(rec["image_path"]).name.lower(), rec)
        if rec["image_name"]:
            by_name[rec["image_name"].lower()] = rec
            by_stem[Path(rec["image_name"]).stem.lower()] = rec
        if rec["image_id"]:
            by_id[rec["image_id"].lower()] = rec
        if rec["brand_id"]:
            by_brand_id[rec["brand_id"].lower()] = rec
        if rec["brand_name"]:
            by_brand_name[rec["brand_name"].lower()] = rec

    matched_records: List[Dict[str, Any]] = []
    for img in image_records:
        item = dict(img)
        hit = None
        match_type = "none"
        match_conf = 0.0
        needs_confirm = False

        norm_path = os.path.normcase(img["image_path"])
        rel_path = os.path.normcase(img.get("relative_path", ""))
        fname_l = img["image_name"].lower()
        stem_l = img["image_stem"].lower()
        brand_guess_l = (img.get("brand_guess") or "").lower()

        if norm_path in by_path or rel_path in by_path:
            hit = by_path.get(norm_path) or by_path.get(rel_path)
            match_type, match_conf = "exact_path", 100.0
        elif fname_l in by_name:
            hit = by_name[fname_l]
            match_type, match_conf = "exact_filename", 100.0
        elif stem_l in by_stem:
            hit = by_stem[stem_l]
            match_type, match_conf = "exact_stem", 98.0
        elif stem_l in by_id:
            hit = by_id[stem_l]
            match_type, match_conf = "image_id", 98.0
        elif brand_guess_l and brand_guess_l in by_brand_id:
            hit = by_brand_id[brand_guess_l]
            match_type, match_conf = "brand_id", 95.0
        elif brand_guess_l and brand_guess_l in by_brand_name:
            hit = by_brand_name[brand_guess_l]
            match_type, match_conf = "brand_name", 95.0
        elif use_fuzzy_fallback:
            best_sc = 0.0
            best_row = None
            if by_name:
                for k, gt_row in by_name.items():
                    sc = fuzz.ratio(fname_l, k)
                    if sc > best_sc:
                        best_sc = sc
                        best_row = gt_row
            if best_sc < fuzzy_threshold and brand_guess_l and by_brand_name:
                for k, gt_row in by_brand_name.items():
                    sc = fuzz.ratio(brand_guess_l, k)
                    if sc > best_sc:
                        best_sc = sc
                        best_row = gt_row
            if best_row is not None and best_sc >= fuzzy_threshold:
                hit = best_row
                match_type = "fuzzy"
                match_conf = float(best_sc)
                needs_confirm = True

        if hit:
            actual_brand = hit.get("brand_name") or hit.get("expected_result") or ""
            corr_flag = hit.get("correct_annotation", "").lower()
            if corr_flag in {"false", "0", "no", "unverified"}:
                verified = False
            elif corr_flag in {"true", "1", "yes", "verified"}:
                verified = True
            else:
                verified = treat_all_matched_as_verified and not needs_confirm and bool(actual_brand)

            item.update({
                "actual_brand": actual_brand,
                "actual_brand_id": hit.get("brand_id", ""),
                "actual_category": hit.get("category", ""),
                "actual_logo": hit.get("logo_name", ""),
                "actual_symbol": hit.get("symbol", ""),
                "supplier_name": hit.get("supplier_name", ""),
                "gt_status": "VERIFIED" if verified else ("UNCERTAIN MATCH" if needs_confirm else "UNVERIFIED"),
                "gt_match_type": match_type,
                "gt_match_confidence": match_conf,
                "gt_verified": verified,
                "gt_needs_confirmation": needs_confirm,
            })
        else:
            item.update({
                "actual_brand": "",
                "actual_brand_id": "",
                "actual_category": "",
                "actual_logo": "",
                "actual_symbol": "",
                "supplier_name": "",
                "gt_status": "GROUND TRUTH MISSING",
                "gt_match_type": "none",
                "gt_match_confidence": 0.0,
                "gt_verified": False,
                "gt_needs_confirmation": False,
            })
        matched_records.append(item)

    return matched_records
