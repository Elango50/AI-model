"""Single SQLite store (WAL) for swing book, suggestion log, sync history and small key/values."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "ops.sqlite"

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS suggestion_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, asof TEXT NOT NULL, symbol TEXT NOT NULL, decision TEXT NOT NULL, state TEXT NOT NULL,
  p_false REAL, level REAL, entry REAL, stop REAL, target REAL, model_version TEXT, created TEXT NOT NULL,
  resolved INTEGER NOT NULL DEFAULT 0, false_bo INTEGER, outcome TEXT, net_r REAL, UNIQUE(asof, symbol));
CREATE TABLE IF NOT EXISTS swing_positions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, mode TEXT NOT NULL, status TEXT NOT NULL,
  qty INTEGER NOT NULL, entry_limit REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL, max_hold INTEGER NOT NULL,
  signal_date TEXT NOT NULL, created TEXT NOT NULL, entry_date TEXT, entry_px REAL, exit_date TEXT, exit_px REAL,
  exit_reason TEXT, net_pnl REAL, charges REAL, broker_entry_id TEXT, broker_sl_id TEXT, broker_exit_id TEXT, exit_due TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS sync_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT NOT NULL, finished TEXT, ok INTEGER, options TEXT, steps TEXT);
"""


class Store:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.con = sqlite3.connect(str(self.path), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        with self._lock:
            self.con.executescript(SCHEMA)
            self.con.commit()

    def execute(self, sql: str, params: list | tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.con.execute(sql, params)
            self.con.commit()
            return cur

    def query(self, sql: str, params: list | tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.con.execute(sql, params).fetchall()]

    def get(self, key: str, default: Any = None) -> Any:
        rows = self.query("SELECT value FROM kv WHERE key = ?", [key])
        return json.loads(rows[0]["value"]) if rows else default

    def put(self, key: str, value: Any) -> None:
        self.execute("INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     [key, json.dumps(value)])

    def close(self) -> None:
        with self._lock:
            self.con.close()
