"""Rolling SQLite snapshots of the ops store (swing book, suggestion log, audit) via the online backup API."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from .store import Store

KEEP = 30


def snapshot(store: Store, dest: Path | None = None, keep: int = KEEP) -> str:
    dest = Path(dest) if dest else store.path.parent / "backups"
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"ops_{datetime.now():%Y%m%d_%H%M%S}.sqlite"
    with store._lock:
        out = sqlite3.connect(str(target))
        try:
            store.con.backup(out)
        finally:
            out.close()
    monthly = dest / f"archive_{datetime.now():%Y%m}.sqlite"     # one per month, never pruned (record retention)
    if not monthly.exists():
        import shutil
        shutil.copyfile(target, monthly)
    for old in sorted(dest.glob("ops_*.sqlite"))[:-keep]:
        old.unlink(missing_ok=True)
    return target.name
