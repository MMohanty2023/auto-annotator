"""
SQLite persistence for the AI Image Detection & Accuracy Testing feature.

Adds NEW tables to the existing brand_accuracy.db (existing tables are untouched):
  - detection_runs        one row per detection batch (model, threshold, counts)
  - detection_results     the genuine model output for every processed image
  - verified_ground_truth human-confirmed Ground Truth, keyed by image content hash
  - gt_audit_log          append-only history of every Ground Truth change

Model predictions are never written into verified_ground_truth by this module;
only explicit human confirmations (or a confirmed Excel/CSV import) are.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from config.settings import DB_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid TEXT UNIQUE,
    created_at TEXT,
    model_name TEXT,
    model_path TEXT,
    model_version TEXT,
    model_backend TEXT,
    confidence_threshold REAL,
    input_mode TEXT,
    total_images INTEGER DEFAULT 0,
    processed_images INTEGER DEFAULT 0,
    failed_images INTEGER DEFAULT 0,
    status TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS detection_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER,
    image_hash TEXT,
    image_name TEXT,
    image_path TEXT,
    source_path TEXT,
    relative_folder TEXT,
    width INTEGER,
    height INTEGER,
    predicted_brand TEXT,
    predicted_brand_id TEXT,
    predicted_category TEXT,
    predicted_logo TEXT,
    predicted_symbol TEXT,
    confidence REAL,
    top3_json TEXT,
    detections_json TEXT,
    processing_time_ms REAL,
    prediction_state TEXT,
    error_message TEXT,
    created_at TEXT,
    FOREIGN KEY(run_id) REFERENCES detection_runs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_det_results_run ON detection_results(run_id);
CREATE INDEX IF NOT EXISTS idx_det_results_hash ON detection_results(image_hash);

CREATE TABLE IF NOT EXISTS verified_ground_truth (
    image_hash TEXT PRIMARY KEY,
    image_name TEXT,
    image_path TEXT,
    brand_name TEXT NOT NULL,
    brand_id TEXT,
    category TEXT,
    product_name TEXT,
    source TEXT,
    verified_by TEXT,
    verified_at TEXT,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_vgt_name ON verified_ground_truth(image_name);

CREATE TABLE IF NOT EXISTS gt_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    image_hash TEXT,
    image_name TEXT,
    action TEXT,
    source TEXT,
    previous_brand TEXT,
    new_brand TEXT,
    previous_brand_id TEXT,
    new_brand_id TEXT,
    previous_category TEXT,
    new_category TEXT,
    model_prediction TEXT,
    model_confidence REAL,
    user TEXT,
    note TEXT
);
"""


class DetectionStore:
    """Persistence layer for detection runs, genuine predictions, verified GT and audit history."""

    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    # ------------------------------------------------------------------ runs
    def create_run(self, meta: Dict[str, Any]) -> int:
        uid = meta.get("run_uid") or datetime.now().strftime("RUN_%Y%m%d_%H%M%S_%f")
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO detection_runs (run_uid, created_at, model_name, model_path, model_version,
                       model_backend, confidence_threshold, input_mode, total_images, status, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    uid, self._now(), meta.get("model_name", ""), meta.get("model_path", ""),
                    meta.get("model_version", ""), meta.get("model_backend", ""),
                    meta.get("confidence_threshold"), meta.get("input_mode", ""),
                    int(meta.get("total_images", 0)), "running", meta.get("notes", ""),
                ),
            )
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, processed: int, failed: int, status: str = "completed") -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE detection_runs SET processed_images = ?, failed_images = ?, status = ? WHERE id = ?",
                (int(processed), int(failed), status, run_id),
            )

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM detection_runs ORDER BY id DESC").fetchall()]

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM detection_runs WHERE id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    # --------------------------------------------------------------- results
    def save_result(self, run_id: int, r: Dict[str, Any]) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO detection_results (run_id, image_hash, image_name, image_path, source_path,
                       relative_folder, width, height, predicted_brand, predicted_brand_id, predicted_category,
                       predicted_logo, predicted_symbol, confidence, top3_json, detections_json,
                       processing_time_ms, prediction_state, error_message, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id, r.get("image_hash", ""), r.get("image_name", ""), r.get("image_path", ""),
                    r.get("source_path", ""), r.get("relative_folder", ""), r.get("width"), r.get("height"),
                    r.get("predicted_brand"), r.get("predicted_brand_id"), r.get("predicted_category"),
                    r.get("predicted_logo"), r.get("predicted_symbol"), r.get("confidence"),
                    json.dumps(r.get("top3_predictions") or []), json.dumps(r.get("raw_detections") or []),
                    r.get("processing_time_ms"), r.get("prediction_state", ""), r.get("error_message", ""),
                    self._now(),
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _decode_result(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["top3_predictions"] = json.loads(d.pop("top3_json") or "[]")
        d["raw_detections"] = json.loads(d.pop("detections_json") or "[]")
        return d

    def get_run_results(self, run_id: int) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM detection_results WHERE run_id = ? ORDER BY id ASC", (run_id,)
            ).fetchall()
            return [self._decode_result(r) for r in rows]

    def get_latest_results_per_image(self) -> List[Dict[str, Any]]:
        """Most recent prediction for every distinct image across all runs."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM detection_results WHERE id IN (
                       SELECT MAX(id) FROM detection_results GROUP BY image_hash)
                   ORDER BY id ASC"""
            ).fetchall()
            return [self._decode_result(r) for r in rows]

    # ----------------------------------------------------------- ground truth
    def get_verified_gt(self, image_hash: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM verified_ground_truth WHERE image_hash = ?", (image_hash,)
            ).fetchone()
            return dict(row) if row else None

    def get_verified_gt_map(self, hashes: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        hashes = [h for h in set(hashes) if h]
        out: Dict[str, Dict[str, Any]] = {}
        with self._conn() as conn:
            for i in range(0, len(hashes), 500):
                chunk = hashes[i:i + 500]
                q = f"SELECT * FROM verified_ground_truth WHERE image_hash IN ({','.join('?' * len(chunk))})"
                for row in conn.execute(q, chunk).fetchall():
                    out[row["image_hash"]] = dict(row)
        return out

    def get_manual_annotation_gt(self) -> Dict[str, Dict[str, Any]]:
        """
        Previously verified manual annotations from the EXISTING manual_annotations table
        (written by the original annotation tools), keyed by lower-case path and filename.
        Read-only: this feature never modifies that table.
        """
        out: Dict[str, Dict[str, Any]] = {}
        with self._conn() as conn:
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='manual_annotations'"
            ).fetchone()
            if not exists:
                return out
            rows = conn.execute(
                "SELECT * FROM manual_annotations WHERE verified = 1 AND TRIM(COALESCE(brand_name, '')) != ''"
            ).fetchall()
            for r in rows:
                d = dict(r)
                if d.get("image_path"):
                    out["path:" + str(d["image_path"]).lower()] = d
                if d.get("image_name"):
                    out.setdefault("name:" + str(d["image_name"]).lower(), d)
        return out

    def save_verified_gt(
        self,
        image_hash: str,
        image_name: str,
        image_path: str,
        brand_name: str,
        brand_id: str = "",
        category: str = "",
        product_name: str = "",
        source: str = "manual",
        verified_by: str = "",
        notes: str = "",
        model_prediction: Optional[str] = None,
        model_confidence: Optional[float] = None,
        action: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Insert or update a human-confirmed Ground Truth record and append an audit entry."""
        brand_name = (brand_name or "").strip()
        if not image_hash:
            raise ValueError("image_hash is required")
        if not brand_name:
            raise ValueError("A verified Ground Truth record needs a brand name")
        prev = self.get_verified_gt(image_hash)
        if action is None:
            if prev is None:
                action = "CREATE"
            elif (prev.get("brand_name") or "").strip().lower() != brand_name.lower():
                action = "CORRECT"
            else:
                action = "UPDATE"
        now = self._now()
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO verified_ground_truth (image_hash, image_name, image_path, brand_name, brand_id,
                       category, product_name, source, verified_by, verified_at, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(image_hash) DO UPDATE SET
                       image_name = excluded.image_name, image_path = excluded.image_path,
                       brand_name = excluded.brand_name, brand_id = excluded.brand_id,
                       category = excluded.category, product_name = excluded.product_name,
                       source = excluded.source, verified_by = excluded.verified_by,
                       verified_at = excluded.verified_at, notes = excluded.notes""",
                (image_hash, image_name, image_path, brand_name, (brand_id or "").strip(),
                 (category or "").strip(), (product_name or "").strip(), source, verified_by, now, notes),
            )
            conn.execute(
                """INSERT INTO gt_audit_log (timestamp, image_hash, image_name, action, source, previous_brand,
                       new_brand, previous_brand_id, new_brand_id, previous_category, new_category,
                       model_prediction, model_confidence, user, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (now, image_hash, image_name, action, source,
                 (prev or {}).get("brand_name"), brand_name,
                 (prev or {}).get("brand_id"), (brand_id or "").strip(),
                 (prev or {}).get("category"), (category or "").strip(),
                 model_prediction, model_confidence, verified_by, notes),
            )
        return self.get_verified_gt(image_hash) or {}

    def revoke_verified_gt(self, image_hash: str, user: str = "", note: str = "") -> bool:
        prev = self.get_verified_gt(image_hash)
        if prev is None:
            return False
        with self._conn() as conn:
            conn.execute("DELETE FROM verified_ground_truth WHERE image_hash = ?", (image_hash,))
            conn.execute(
                """INSERT INTO gt_audit_log (timestamp, image_hash, image_name, action, source, previous_brand,
                       new_brand, previous_brand_id, new_brand_id, previous_category, new_category,
                       model_prediction, model_confidence, user, note)
                   VALUES (?, ?, ?, 'REVOKE', ?, ?, NULL, ?, NULL, ?, NULL, NULL, NULL, ?, ?)""",
                (self._now(), image_hash, prev.get("image_name"), prev.get("source"),
                 prev.get("brand_name"), prev.get("brand_id"), prev.get("category"), user, note),
            )
        return True

    def get_audit_log(self, image_hash: Optional[str] = None, limit: int = 5000) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if image_hash:
                rows = conn.execute(
                    "SELECT * FROM gt_audit_log WHERE image_hash = ? ORDER BY id DESC LIMIT ?", (image_hash, limit)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM gt_audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
