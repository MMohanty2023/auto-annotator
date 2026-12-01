"""SQLite database manager for sessions, predictions, manual annotations, and quality metrics."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DB_PATH


class DBManager:
    """Manages SQLite persistence for testing history, predictions, and manual annotations."""

    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS test_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_uid TEXT UNIQUE,
                    dataset_name TEXT,
                    dataset_path TEXT,
                    model_name TEXT,
                    model_version TEXT,
                    model_backend TEXT,
                    testing_date TEXT,
                    status TEXT,
                    total_images INTEGER DEFAULT 0,
                    verified_images INTEGER DEFAULT 0,
                    correct_predictions INTEGER DEFAULT 0,
                    incorrect_predictions INTEGER DEFAULT 0,
                    missing_gt_count INTEGER DEFAULT 0,
                    overall_accuracy REAL,
                    avg_confidence REAL,
                    config_json TEXT,
                    metrics_json TEXT,
                    output_dir TEXT
                );

                CREATE TABLE IF NOT EXISTS image_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    image_name TEXT,
                    image_path TEXT,
                    folder_name TEXT,
                    relative_folder TEXT,
                    actual_brand TEXT,
                    actual_brand_id TEXT,
                    actual_category TEXT,
                    actual_logo TEXT,
                    actual_symbol TEXT,
                    gt_verified INTEGER DEFAULT 0,
                    gt_status TEXT,
                    predicted_brand TEXT,
                    predicted_brand_id TEXT,
                    predicted_category TEXT,
                    predicted_logo TEXT,
                    predicted_symbol TEXT,
                    confidence REAL,
                    top3_json TEXT,
                    bbox_json TEXT,
                    is_correct INTEGER,
                    processing_time_ms REAL,
                    model_version TEXT,
                    annotation_status TEXT,
                    error_message TEXT,
                    FOREIGN KEY(session_id) REFERENCES test_sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS manual_annotations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT UNIQUE,
                    image_name TEXT,
                    folder_name TEXT,
                    brand_name TEXT,
                    brand_id TEXT,
                    category TEXT,
                    logo_name TEXT,
                    symbol_name TEXT,
                    boxes_json TEXT,
                    comments TEXT,
                    verified INTEGER DEFAULT 1,
                    is_reference INTEGER DEFAULT 0,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS auto_annotations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT UNIQUE,
                    image_name TEXT,
                    folder_name TEXT,
                    method TEXT,
                    predicted_brand TEXT,
                    brand_id TEXT,
                    logo_symbol TEXT,
                    confidence REAL,
                    matched_text TEXT,
                    strategy_variant TEXT,
                    boxes_json TEXT,
                    annotated_image_path TEXT,
                    label_txt_path TEXT,
                    status TEXT,
                    updated_at TEXT
                );
                """
            )

    def create_session(self, data: Dict[str, Any]) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO test_sessions (
                    session_uid, dataset_name, dataset_path, model_name,
                    model_version, model_backend, testing_date, status,
                    total_images, verified_images, correct_predictions,
                    incorrect_predictions, missing_gt_count, overall_accuracy,
                    avg_confidence, config_json, metrics_json, output_dir
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data.get("session_uid") or datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
                    data.get("dataset_name", ""),
                    data.get("dataset_path", ""),
                    data.get("model_name", ""),
                    data.get("model_version", ""),
                    data.get("model_backend", ""),
                    data.get("testing_date") or datetime.now().isoformat(timespec="seconds"),
                    data.get("status", "completed"),
                    int(data.get("total_images", 0)),
                    int(data.get("verified_images", 0)),
                    int(data.get("correct_predictions", 0)),
                    int(data.get("incorrect_predictions", 0)),
                    int(data.get("missing_gt_count", 0)),
                    data.get("overall_accuracy"),
                    data.get("avg_confidence"),
                    json.dumps(data.get("config", {})),
                    json.dumps(data.get("metrics", {})),
                    data.get("output_dir", ""),
                ),
            )
            return int(cur.lastrowid)

    def update_session(self, session_id: int, updates: Dict[str, Any]) -> None:
        allowed = {
            "status", "total_images", "verified_images", "correct_predictions",
            "incorrect_predictions", "missing_gt_count", "overall_accuracy",
            "avg_confidence", "metrics_json", "output_dir",
        }
        parts, vals = [], []
        for k, v in updates.items():
            if k in allowed:
                parts.append(f"{k} = ?")
                vals.append(json.dumps(v) if k == "metrics_json" and not isinstance(v, str) else v)
        if not parts:
            return
        vals.append(session_id)
        with self._conn() as conn:
            conn.execute(f"UPDATE test_sessions SET {', '.join(parts)} WHERE id = ?", vals)

    def save_predictions(self, session_id: int, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT INTO image_predictions (
                    session_id, image_name, image_path, folder_name, relative_folder,
                    actual_brand, actual_brand_id, actual_category, actual_logo, actual_symbol,
                    gt_verified, gt_status, predicted_brand, predicted_brand_id,
                    predicted_category, predicted_logo, predicted_symbol, confidence,
                    top3_json, bbox_json, is_correct, processing_time_ms,
                    model_version, annotation_status, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        r.get("image_name", ""),
                        r.get("image_path", ""),
                        r.get("folder_name", ""),
                        r.get("relative_folder", ""),
                        r.get("actual_brand", ""),
                        r.get("actual_brand_id", ""),
                        r.get("actual_category", ""),
                        r.get("actual_logo", ""),
                        r.get("actual_symbol", ""),
                        1 if r.get("gt_verified") else 0,
                        r.get("gt_status", ""),
                        r.get("predicted_brand", ""),
                        r.get("predicted_brand_id", ""),
                        r.get("predicted_category", ""),
                        r.get("predicted_logo", ""),
                        r.get("predicted_symbol", ""),
                        r.get("confidence"),
                        json.dumps(r.get("top3_predictions", [])),
                        json.dumps(r.get("bbox")) if r.get("bbox") is not None else None,
                        None if r.get("is_correct") is None else (1 if r.get("is_correct") else 0),
                        r.get("processing_time_ms"),
                        r.get("model_version", ""),
                        r.get("annotation_status", ""),
                        r.get("error_message", ""),
                    )
                    for r in rows
                ],
            )

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM test_sessions ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM test_sessions WHERE id = ?", (session_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_session_predictions(self, session_id: int) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM image_predictions WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["top3_predictions"] = json.loads(d.get("top3_json") or "[]")
                d["bbox"] = json.loads(d["bbox_json"]) if d.get("bbox_json") else None
                d["gt_verified"] = bool(d.get("gt_verified"))
                d["is_correct"] = None if d["is_correct"] is None else bool(d["is_correct"])
                result.append(d)
            return result

    def upsert_manual_annotation(self, data: Dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO manual_annotations (
                    image_path, image_name, folder_name, brand_name, brand_id,
                    category, logo_name, symbol_name, boxes_json, comments,
                    verified, is_reference, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_path) DO UPDATE SET
                    brand_name = excluded.brand_name,
                    brand_id = excluded.brand_id,
                    category = excluded.category,
                    logo_name = excluded.logo_name,
                    symbol_name = excluded.symbol_name,
                    boxes_json = excluded.boxes_json,
                    comments = excluded.comments,
                    verified = excluded.verified,
                    is_reference = excluded.is_reference,
                    updated_at = excluded.updated_at
                """,
                (
                    str(data["image_path"]),
                    data.get("image_name", Path(data["image_path"]).name),
                    data.get("folder_name", ""),
                    data.get("brand_name", ""),
                    data.get("brand_id", ""),
                    data.get("category", ""),
                    data.get("logo_name", ""),
                    data.get("symbol_name", ""),
                    json.dumps(data.get("boxes", [])),
                    data.get("comments", ""),
                    1 if data.get("verified", True) else 0,
                    1 if data.get("is_reference", False) else 0,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )

    def list_manual_annotations(self, only_references: bool = False) -> List[Dict[str, Any]]:
        query = "SELECT * FROM manual_annotations"
        if only_references:
            query += " WHERE is_reference = 1"
        query += " ORDER BY updated_at DESC"
        with self._conn() as conn:
            rows = conn.execute(query).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["boxes"] = json.loads(d.get("boxes_json") or "[]")
                d["verified"] = bool(d.get("verified"))
                d["is_reference"] = bool(d.get("is_reference"))
                out.append(d)
            return out

    def upsert_auto_annotation(self, data: Dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO auto_annotations (
                    image_path, image_name, folder_name, method, predicted_brand,
                    brand_id, logo_symbol, confidence, matched_text, strategy_variant,
                    boxes_json, annotated_image_path, label_txt_path, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_path) DO UPDATE SET
                    method = excluded.method,
                    predicted_brand = excluded.predicted_brand,
                    brand_id = excluded.brand_id,
                    logo_symbol = excluded.logo_symbol,
                    confidence = excluded.confidence,
                    matched_text = excluded.matched_text,
                    strategy_variant = excluded.strategy_variant,
                    boxes_json = excluded.boxes_json,
                    annotated_image_path = excluded.annotated_image_path,
                    label_txt_path = excluded.label_txt_path,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    str(data["image_path"]),
                    data.get("image_name", Path(data["image_path"]).name),
                    data.get("folder_name", ""),
                    data.get("method", "keyword_ocr"),
                    data.get("predicted_brand", ""),
                    data.get("brand_id", ""),
                    data.get("logo_symbol", ""),
                    data.get("confidence"),
                    data.get("matched_text", ""),
                    data.get("strategy_variant", ""),
                    json.dumps(data.get("boxes", [])),
                    data.get("annotated_image_path", ""),
                    data.get("label_txt_path", ""),
                    data.get("status", "FOUND"),
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )

    def list_auto_annotations(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM auto_annotations ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["boxes"] = json.loads(d.get("boxes_json") or "[]")
                out.append(d)
            return out
