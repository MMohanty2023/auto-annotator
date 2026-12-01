"""File-safety layer: backups, recovery manifests, dry runs and an operation log.

Every modification of user data goes through a :class:`SafetySession`:

* before a file is first changed in a session, its original bytes are copied to
  ``<workspace>/backups/<session_id>/<mirrored absolute path>``;
* files are never deleted directly by bulk tools - they are *quarantined*
  (moved to ``<workspace>/quarantine/<session_id>/...``);
* every action is recorded in ``<workspace>/manifests/<session_id>.json`` and
  appended to ``<workspace>/operations.log.jsonl``;
* :func:`restore_session` reverses a manifest, and the restore itself runs in a
  new session, so a restore can be undone as well;
* with ``dry_run=True`` nothing on disk is touched; actions are only recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .settings import workspace_dir


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _key(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def mirror_path(path: str | Path) -> Path:
    """Map an absolute path to a relative one usable under a backup folder."""
    resolved = Path(path).resolve()
    drive = re.sub(r"[^A-Za-z0-9]+", "_", resolved.drive).strip("_") or "root"
    return Path(drive) / resolved.relative_to(resolved.anchor)


class SafetySession:
    """Groups the file operations of one user action into one recoverable unit."""

    def __init__(self, operation: str, dry_run: bool = False,
                 workspace: str | Path | None = None, autoflush: bool = True):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", operation).strip("_").lower() or "operation"
        self.operation = operation
        self.dry_run = dry_run
        self.autoflush = autoflush
        self.session_id = f"{stamp}_{slug}"
        self.workspace = Path(workspace) if workspace else workspace_dir()
        self.backup_root = self.workspace / "backups" / self.session_id
        self.quarantine_root = self.workspace / "quarantine" / self.session_id
        self.manifest_path = self.workspace / "manifests" / f"{self.session_id}.json"
        self.oplog_path = self.workspace / "operations.log.jsonl"
        self.started = _now()
        self.finished: Optional[str] = None
        self.entries: List[Dict[str, Any]] = []
        self._backups: Dict[str, Optional[str]] = {}

    # ------------------------------------------------------------------ log
    def _record(self, action: str, **fields: Any) -> Dict[str, Any]:
        entry = {"action": action, "time": _now(), **fields}
        self.entries.append(entry)
        if not self.dry_run:
            self.oplog_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.oplog_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"session": self.session_id, **entry}) + "\n")
            if self.autoflush:
                self.flush()
        return entry

    def flush(self) -> None:
        if self.dry_run:
            return
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": self.session_id,
            "operation": self.operation,
            "started": self.started,
            "finished": self.finished,
            "workspace": str(self.workspace),
            "entries": self.entries,
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def finish(self) -> Dict[str, int]:
        self.finished = _now()
        if not self.dry_run and self.entries:
            self.flush()
        return self.summary()

    def summary(self) -> Dict[str, int]:
        return dict(Counter(entry["action"] for entry in self.entries))

    # -------------------------------------------------------------- backups
    def backup(self, path: str | Path) -> Optional[Path]:
        """Copy a file's current bytes once per session. Returns the backup path."""
        key = _key(path)
        if key in self._backups:
            stored = self._backups[key]
            return Path(stored) if stored else None
        source = Path(path)
        if not source.is_file():
            self._backups[key] = None
            return None
        destination = self.backup_root / mirror_path(source)
        if not self.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        self._backups[key] = str(destination)
        self._record("backup", path=str(source.resolve()), backup=str(destination),
                     sha256=None if self.dry_run else sha256_file(source))
        return destination

    def backup_path_for(self, path: str | Path) -> Optional[str]:
        return self._backups.get(_key(path))

    # ----------------------------------------------------------- operations
    def write_text(self, path: str | Path, text: str, encoding: str = "utf-8") -> bool:
        """Atomically write text, backing up the old file. Returns False if unchanged."""
        target = Path(path)
        data = text.encode(encoding)
        existed = target.is_file()
        if existed and target.read_bytes() == data:
            return False
        self.backup(target)
        if not self.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".beviq.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, target)
        self._record("modified" if existed else "created", path=str(target.resolve()),
                     backup=self.backup_path_for(target),
                     sha256=hashlib.sha256(data).hexdigest())
        return True

    def mark_modified(self, path: str | Path) -> None:
        """Record a change made by external code. Call :meth:`backup` first."""
        target = Path(path)
        self._record("modified", path=str(target.resolve()), backup=self.backup_path_for(target),
                     sha256=sha256_file(target) if target.is_file() and not self.dry_run else None)

    def delete(self, path: str | Path) -> bool:
        """Delete one file after backing it up (single-file user actions only)."""
        target = Path(path)
        if not target.is_file():
            return False
        backup = self.backup(target)
        if not self.dry_run:
            target.unlink()
        self._record("deleted", path=str(target.resolve()), backup=str(backup) if backup else None)
        return True

    def quarantine(self, path: str | Path) -> Optional[Path]:
        """Move a file out of the dataset into the session quarantine folder."""
        source = Path(path)
        if not source.is_file():
            return None
        destination = self.quarantine_root / mirror_path(source)
        if not self.dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
        self._record("quarantined", path=str(source.resolve()), dest=str(destination))
        return destination

    def rename(self, source: str | Path, destination: str | Path) -> None:
        source, destination = Path(source), Path(destination)
        if destination.exists() and _key(destination) != _key(source):
            raise FileExistsError(f"Refusing to overwrite existing file: {destination}")
        if not self.dry_run:
            os.rename(source, destination)
        self._record("renamed", path=str(source.resolve()), dest=str(destination.resolve()))

    def move_tree(self, source: str | Path, destination: str | Path) -> None:
        source, destination = Path(source), Path(destination)
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing folder: {destination}")
        if not self.dry_run:
            shutil.move(str(source), str(destination))
        self._record("moved", path=str(source.resolve()), dest=str(destination.resolve()))

    def copy_tree(self, source: str | Path, destination: str | Path) -> None:
        source, destination = Path(source), Path(destination)
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite existing folder: {destination}")
        if not self.dry_run:
            shutil.copytree(source, destination)
        self._record("copied", path=str(source.resolve()), dest=str(destination.resolve()))


# ---------------------------------------------------------------- restore
def load_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def restore_session(manifest_path: str | Path, dry_run: bool = False,
                    workspace: str | Path | None = None) -> Dict[str, Any]:
    """Return every file touched by a manifest to its state at session start.

    * files that had a backup get their original bytes back;
    * files created by the session are removed (only if still unchanged);
    * renames, moves and quarantines are reversed, newest first;
    * copied folders are left in place (deleting them could lose later work);
    * a file changed again *after* the session is skipped, never clobbered.

    Files overwritten by the restore are backed up in a new session, so a
    restore is itself restorable.
    """
    manifest = load_manifest(manifest_path)
    entries = manifest.get("entries", [])
    session = SafetySession(f"restore {manifest.get('session_id', '')}", dry_run=dry_run,
                            workspace=workspace or manifest.get("workspace"))
    restored: List[str] = []
    skipped: List[Dict[str, str]] = []

    # 1. File contents, grouped per path.
    content: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        action = entry.get("action")
        if action not in {"backup", "modified", "created", "deleted"}:
            continue
        info = content.setdefault(_key(entry["path"]), {
            "path": entry["path"], "backup": None, "last_sha": None, "deleted": False})
        if entry.get("backup") and not info["backup"]:
            info["backup"] = entry["backup"]
        if action in {"modified", "created"}:
            info["last_sha"], info["deleted"] = entry.get("sha256"), False
        elif action == "deleted":
            info["last_sha"], info["deleted"] = None, True

    for info in content.values():
        path = Path(info["path"])
        try:
            current_sha = sha256_file(path) if path.is_file() else None
            if info["deleted"] and current_sha is not None:
                skipped.append({"path": str(path), "reason": "file was recreated after this session"})
                continue
            if (not info["deleted"] and info["last_sha"] and current_sha
                    and current_sha != info["last_sha"]):
                skipped.append({"path": str(path), "reason": "file changed after this session"})
                continue
            if info["backup"]:
                backup = Path(info["backup"])
                if not backup.is_file():
                    skipped.append({"path": str(path), "reason": "backup file is missing"})
                    continue
                if current_sha == sha256_file(backup):
                    continue
                session.backup(path)
                if not dry_run:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(backup, path)
                session._record("restored_file", path=str(path), source=str(backup))
                restored.append(str(path))
            elif current_sha is not None:
                session.delete(path)
                restored.append(str(path))
        except OSError as error:
            skipped.append({"path": str(path), "reason": str(error)})

    # 2. Path changes, newest first.
    for entry in reversed(entries):
        action = entry.get("action")
        if action == "copied":
            skipped.append({"path": entry.get("dest", ""), "reason": "copied folder left in place"})
            continue
        if action not in {"renamed", "moved", "quarantined"}:
            continue
        path, dest = Path(entry["path"]), Path(entry["dest"])
        try:
            if not dest.exists():
                skipped.append({"path": str(path), "reason": f"{dest} no longer exists"})
            elif path.exists() and _key(path) != _key(dest):
                skipped.append({"path": str(path), "reason": "original location is occupied"})
            else:
                if not dry_run:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dest), str(path))
                session._record("restored_move", path=str(dest), dest=str(path))
                restored.append(str(path))
        except OSError as error:
            skipped.append({"path": str(path), "reason": str(error)})

    session.finish()
    return {"restored": restored, "skipped": skipped,
            "restore_manifest": None if dry_run or not session.entries
            else str(session.manifest_path)}


def list_manifests(workspace: str | Path | None = None) -> List[Path]:
    folder = Path(workspace or workspace_dir()) / "manifests"
    return sorted(folder.glob("*.json"), reverse=True) if folder.is_dir() else []


# ----------------------------------------------------- manual-edit helpers
_edit_session: Optional[SafetySession] = None


def edit_session() -> SafetySession:
    """Long-lived session that backs up labels before manual saves/deletes."""
    global _edit_session
    if _edit_session is None:
        _edit_session = SafetySession("manual edits")
    return _edit_session


def safe_write_label(path: str | Path, text: str, session: SafetySession | None = None) -> bool:
    return (session or edit_session()).write_text(path, text)


def safe_remove_label(path: str | Path, session: SafetySession | None = None) -> bool:
    return (session or edit_session()).delete(path)
