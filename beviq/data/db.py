"""SQLite database for Auto Annotator.

Brand IDs are INTEGER PRIMARY KEY AUTOINCREMENT, so an ID is never reused,
even after a brand is deleted. Annotations are the source of truth; YOLO,
JSON and CSV files are exports.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from beviq.core.settings import workspace_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS brands (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL UNIQUE COLLATE NOCASE,
    aliases       TEXT NOT NULL DEFAULT '',      -- '|' separated alternative names
    category      TEXT NOT NULL DEFAULT '',      -- e.g. Beer, Soft drink, Water
    active        INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS brand_logos (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_id  INTEGER NOT NULL REFERENCES brands(id) ON DELETE CASCADE,
    path      TEXT NOT NULL,                     -- logo reference image (copied into workspace)
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS datasets (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    root       TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id  INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    path        TEXT NOT NULL UNIQUE,
    folder      TEXT NOT NULL DEFAULT '',        -- sub-folder name (usually the brand)
    sha256      TEXT NOT NULL DEFAULT '',
    width       INTEGER NOT NULL DEFAULT 0,
    height      INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'unannotated',  -- unannotated|annotated|reviewed|failed
    error       TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_dataset ON images(dataset_id);
CREATE TABLE IF NOT EXISTS annotations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id      INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    category      TEXT NOT NULL,       -- brand_name | brand_symbol | packaging | unspecified
    shape         TEXT NOT NULL,       -- bbox | polygon
    coords        TEXT NOT NULL,       -- JSON, normalised 0..1: [x1,y1,x2,y2] or [[x,y],...]
    brand_id      INTEGER REFERENCES brands(id),   -- NULL = unknown brand
    packaging     TEXT NOT NULL DEFAULT '',
    volume_ml     REAL,
    text          TEXT NOT NULL DEFAULT '',        -- OCR text that produced it
    confidence    REAL,
    source        TEXT NOT NULL,       -- ai | manual | imported
    method        TEXT NOT NULL DEFAULT '',        -- which model / algorithm
    status        TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected
    locked        INTEGER NOT NULL DEFAULT 0,      -- 1 = manual/approved: AI runs never overwrite
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ann_image ON annotations(image_id);
CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL,       -- auto_annotation | import | export | training | validation
    dataset_id    INTEGER,
    mode          TEXT NOT NULL DEFAULT '',
    models        TEXT NOT NULL DEFAULT '',
    settings      TEXT NOT NULL DEFAULT '',
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL DEFAULT 'running',  -- running|completed|cancelled|failed
    total         INTEGER NOT NULL DEFAULT 0,
    succeeded     INTEGER NOT NULL DEFAULT 0,
    failed        INTEGER NOT NULL DEFAULT 0,
    annotations   INTEGER NOT NULL DEFAULT 0,
    output        TEXT NOT NULL DEFAULT '',
    error_report  TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS history (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    annotation_id INTEGER,
    image_id      INTEGER,
    action        TEXT NOT NULL,       -- created | updated | approved | rejected | deleted
    detail        TEXT NOT NULL DEFAULT '',
    at            TEXT NOT NULL
);
"""

_lock = threading.RLock()


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def default_db_path() -> Path:
    return workspace_dir() / "beviq.db"


class Database:
    """Thin thread-safe wrapper; one connection per instance."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        with _lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    def execute(self, sql: str, params=()) -> sqlite3.Cursor:
        with _lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def executemany(self, sql: str, rows) -> None:
        with _lock:
            self.conn.executemany(sql, rows)
            self.conn.commit()

    def query(self, sql: str, params=()) -> list[sqlite3.Row]:
        with _lock:
            return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params=()) -> Optional[sqlite3.Row]:
        with _lock:
            return self.conn.execute(sql, params).fetchone()

    def close(self) -> None:
        self.conn.close()
