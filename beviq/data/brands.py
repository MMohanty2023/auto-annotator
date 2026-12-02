"""Master brand database: stable Brand IDs, aliases, categories, logo references."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Iterable, Optional

from .db import Database, now


def format_brand_id(brand_id: Optional[int]) -> str:
    return f"{brand_id:03d}" if brand_id else "UNKNOWN"


class BrandRepository:
    def __init__(self, db: Database):
        self.db = db

    # ------------------------------------------------------------ queries
    def all(self, include_inactive: bool = True) -> list[dict]:
        sql = "SELECT * FROM brands" + ("" if include_inactive else " WHERE active=1") + " ORDER BY id"
        return [self._row(r) for r in self.db.query(sql)]

    def get(self, brand_id: int) -> Optional[dict]:
        row = self.db.one("SELECT * FROM brands WHERE id=?", (brand_id,))
        return self._row(row) if row else None

    def by_name(self, name: str) -> Optional[dict]:
        """Exact (case-insensitive) match on the name or any alias."""
        key = name.strip().lower()
        if not key:
            return None
        row = self.db.one("SELECT * FROM brands WHERE name=? COLLATE NOCASE", (name.strip(),))
        if row:
            return self._row(row)
        for brand in self.all():
            if key in [a.lower() for a in brand["aliases"]]:
                return brand
        return None

    def search(self, text: str) -> list[dict]:
        text = text.strip().lower()
        if not text:
            return self.all()
        return [b for b in self.all()
                if text in b["name"].lower() or any(text in a.lower() for a in b["aliases"])
                or text in b["category"].lower() or text == b["code"]]

    # ------------------------------------------------------------ changes
    def add(self, name: str, aliases: Iterable[str] = (), category: str = "",
            active: bool = True) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("Brand name is required")
        if self.by_name(name):
            raise ValueError(f"Brand '{name}' already exists (or is an alias of another brand)")
        stamp = now()
        cur = self.db.execute(
            "INSERT INTO brands(name, aliases, category, active, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?)",
            (name, self._join(aliases), category.strip(), int(active), stamp, stamp))
        return self.get(cur.lastrowid)

    def ensure(self, name: str, category: str = "") -> dict:
        return self.by_name(name) or self.add(name, category=category)

    def update(self, brand_id: int, name: str | None = None, aliases: Iterable[str] | None = None,
               category: str | None = None, active: bool | None = None) -> dict:
        brand = self.get(brand_id)
        if not brand:
            raise KeyError(brand_id)
        if name is not None and name.strip().lower() != brand["name"].lower():
            other = self.by_name(name)
            if other and other["id"] != brand_id:
                raise ValueError(f"Brand '{name}' already exists")
        self.db.execute(
            "UPDATE brands SET name=?, aliases=?, category=?, active=?, updated_at=? WHERE id=?",
            ((name if name is not None else brand["name"]).strip(),
             self._join(aliases if aliases is not None else brand["aliases"]),
             (category if category is not None else brand["category"]).strip(),
             int(active if active is not None else brand["active"]), now(), brand_id))
        return self.get(brand_id)

    def deactivate(self, brand_id: int) -> dict:
        return self.update(brand_id, active=False)

    def delete(self, brand_id: int) -> None:
        """Delete only when no annotation uses the brand; otherwise deactivate."""
        used = self.db.one("SELECT COUNT(*) AS n FROM annotations WHERE brand_id=?", (brand_id,))["n"]
        if used:
            raise ValueError(f"Brand is used by {used} annotation(s); deactivate it instead")
        self.db.execute("DELETE FROM brands WHERE id=?", (brand_id,))

    # ------------------------------------------------------------- logos
    def add_logo(self, brand_id: int, image_path: str | Path, store_dir: str | Path) -> str:
        source = Path(image_path)
        target_dir = Path(store_dir) / f"brand_{brand_id:03d}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{len(list(target_dir.iterdir())) + 1:03d}{source.suffix.lower()}"
        shutil.copy2(source, target)
        self.db.execute("INSERT INTO brand_logos(brand_id, path, created_at) VALUES (?,?,?)",
                        (brand_id, str(target), now()))
        return str(target)

    def logos(self, brand_id: int) -> list[str]:
        return [r["path"] for r in self.db.query(
            "SELECT path FROM brand_logos WHERE brand_id=? ORDER BY id", (brand_id,))
            if Path(r["path"]).is_file()]

    def remove_logo(self, path: str) -> None:
        self.db.execute("DELETE FROM brand_logos WHERE path=?", (path,))

    # ------------------------------------------------------- import/export
    def import_file(self, path: str | Path) -> dict:
        """Import brands from CSV or Excel. Columns: name, aliases, category, active.

        Existing brands (same name) are updated, never duplicated; their IDs are kept.
        """
        path = Path(path)
        rows = _read_table(path)
        added = updated = skipped = 0
        for row in rows:
            name = str(row.get("name") or row.get("brand") or row.get("brand_name") or "").strip()
            if not name:
                skipped += 1
                continue
            aliases = [a.strip() for a in str(row.get("aliases") or row.get("alternative_names") or "")
                       .replace(";", "|").replace(",", "|").split("|") if a.strip()]
            category = str(row.get("category") or row.get("brand_category") or "").strip()
            active_raw = str(row.get("active", "1")).strip().lower()
            active = active_raw not in {"0", "false", "no", "inactive"}
            existing = self.by_name(name)
            if existing:
                self.update(existing["id"], aliases=sorted(set(existing["aliases"]) | set(aliases)),
                            category=category or existing["category"], active=active)
                updated += 1
            else:
                self.add(name, aliases, category, active)
                added += 1
        return {"added": added, "updated": updated, "skipped": skipped}

    def export_csv(self, path: str | Path) -> Path:
        path = Path(path)
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["brand_id", "name", "aliases", "category", "active", "logo_references"])
            for b in self.all():
                writer.writerow([b["code"], b["name"], "|".join(b["aliases"]), b["category"],
                                 int(b["active"]), "|".join(self.logos(b["id"]))])
        return path

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _join(aliases: Iterable[str]) -> str:
        seen, out = set(), []
        for a in aliases:
            a = str(a).strip()
            if a and a.lower() not in seen:
                seen.add(a.lower())
                out.append(a)
        return "|".join(out)

    @staticmethod
    def _row(row) -> dict:
        d = dict(row)
        d["aliases"] = [a for a in d["aliases"].split("|") if a]
        d["active"] = bool(d["active"])
        d["code"] = format_brand_id(d["id"])
        return d


def _read_table(path: Path) -> list[dict]:
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return []
        header = [str(h or "").strip().lower().replace(" ", "_") for h in rows[0]]
        return [{header[i]: ("" if v is None else v) for i, v in enumerate(r) if i < len(header)}
                for r in rows[1:]]
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return [{str(k or "").strip().lower().replace(" ", "_"): v for k, v in r.items()}
                for r in reader]
