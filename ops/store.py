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
CREATE TABLE IF NOT EXISTS advice_record (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, asof TEXT NOT NULL, symbol TEXT NOT NULL, decision TEXT NOT NULL,
  payload TEXT NOT NULL, digest TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, action TEXT NOT NULL, detail TEXT, ok INTEGER NOT NULL DEFAULT 1);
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

    def audit(self, action: str, detail: str = "", ok: bool = True) -> None:
        from datetime import datetime
        self.execute("INSERT INTO audit_log(ts,action,detail,ok) VALUES(?,?,?,?)",
                     [datetime.now().isoformat(timespec="seconds"), action, str(detail)[:500], int(ok)])

    # ---- append-only, hash-chained record of every idea shown (what was suggested, when, and why)
    def append_advice(self, asof: str, symbol: str, decision: str, payload: dict) -> bool:
        import hashlib
        from datetime import datetime
        body = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.sha256(body.encode()).hexdigest()
        with self._lock:
            last_same = self.query("SELECT digest FROM advice_record WHERE asof=? AND symbol=? ORDER BY id DESC LIMIT 1", [asof, symbol])
            if last_same and last_same[0]["digest"] == digest:
                return False                     # unchanged re-run of the same day: do not duplicate
            prev = self.query("SELECT hash FROM advice_record ORDER BY id DESC LIMIT 1")
            prev_hash = prev[0]["hash"] if prev else "GENESIS"
            ts = datetime.now().isoformat(timespec="seconds")
            h = hashlib.sha256(f"{prev_hash}|{ts}|{asof}|{symbol}|{decision}|{digest}".encode()).hexdigest()
            self.execute("INSERT INTO advice_record(ts,asof,symbol,decision,payload,digest,prev_hash,hash) VALUES(?,?,?,?,?,?,?,?)",
                         [ts, asof, symbol, decision, body, digest, prev_hash, h])
            return True

    def verify_advice(self) -> dict:
        """Recompute the chain; any edited/deleted row breaks it."""
        import hashlib
        prev, n = "GENESIS", 0
        for r in self.query("SELECT * FROM advice_record ORDER BY id"):
            dg = hashlib.sha256(r["payload"].encode()).hexdigest()
            h = hashlib.sha256(f"{prev}|{r['ts']}|{r['asof']}|{r['symbol']}|{r['decision']}|{dg}".encode()).hexdigest()
            if dg != r["digest"] or r["prev_hash"] != prev or h != r["hash"]:
                return {"ok": False, "records": n, "broken_at_id": r["id"]}
            prev, n = r["hash"], n + 1
        return {"ok": True, "records": n, "broken_at_id": None}

    def close(self) -> None:
        with self._lock:
            self.con.close()
