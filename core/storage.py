"""Thread-safe DuckDB persistence for bars, signals, trades, snapshots, and events."""
from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class DuckStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = duckdb.connect(str(self.db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._con.execute(
                """
                CREATE TABLE IF NOT EXISTS bars_1m (
                    trade_date VARCHAR,
                    ts TIMESTAMP,
                    symbol VARCHAR,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume DOUBLE,
                    vwap DOUBLE,
                    source VARCHAR,
                    PRIMARY KEY (symbol, ts, source)
                );
                CREATE TABLE IF NOT EXISTS signals (
                    signal_id VARCHAR PRIMARY KEY,
                    ts TIMESTAMP,
                    symbol VARCHAR,
                    sector VARCHAR,
                    side VARCHAR,
                    setup VARCHAR,
                    score DOUBLE,
                    price DOUBLE,
                    sl DOUBLE,
                    tp DOUBLE,
                    vwap DOUBLE,
                    rvol DOUBLE,
                    rsi DOUBLE,
                    reason VARCHAR,
                    status VARCHAR
                );
                CREATE TABLE IF NOT EXISTS trades (
                    trade_id VARCHAR PRIMARY KEY,
                    trade_date VARCHAR,
                    symbol VARCHAR,
                    sector VARCHAR,
                    side VARCHAR,
                    qty INTEGER,
                    mode VARCHAR,
                    setup VARCHAR,
                    entry_ts TIMESTAMP,
                    exit_ts TIMESTAMP,
                    entry_price DOUBLE,
                    exit_price DOUBLE,
                    sl DOUBLE,
                    tp DOUBLE,
                    gross_pnl DOUBLE,
                    charges DOUBLE,
                    net_pnl DOUBLE,
                    r_multiple DOUBLE,
                    exit_reason VARCHAR
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id VARCHAR,
                    ts TIMESTAMP,
                    level VARCHAR,
                    category VARCHAR,
                    message VARCHAR
                );
                CREATE TABLE IF NOT EXISTS snapshots (
                    ts TIMESTAMP,
                    trade_date VARCHAR,
                    equity DOUBLE,
                    realized_pnl DOUBLE,
                    unrealized_pnl DOUBLE,
                    open_positions INTEGER,
                    mode VARCHAR
                );
                CREATE TABLE IF NOT EXISTS bars_5m_hist (
                    trade_date VARCHAR,
                    ts TIMESTAMP,
                    symbol VARCHAR,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume DOUBLE,
                    prev_close DOUBLE,
                    source VARCHAR,
                    PRIMARY KEY (symbol, ts)
                );
                CREATE TABLE IF NOT EXISTS ml_runs (
                    run_id VARCHAR PRIMARY KEY,
                    ts TIMESTAMP,
                    model_name VARCHAR,
                    artifact_path VARCHAR,
                    samples INTEGER,
                    sessions INTEGER,
                    oos_auc DOUBLE,
                    oos_brier DOUBLE,
                    unfilt_win_rate DOUBLE,
                    unfilt_pf DOUBLE,
                    unfilt_exp_r DOUBLE,
                    filt_trades INTEGER,
                    filt_win_rate DOUBLE,
                    filt_pf DOUBLE,
                    filt_exp_r DOUBLE,
                    threshold DOUBLE
                );
                ALTER TABLE signals ADD COLUMN IF NOT EXISTS ml_prob DOUBLE;
                CREATE TABLE IF NOT EXISTS edge_lab_runs (
                    run_id VARCHAR PRIMARY KEY,
                    ts TIMESTAMP,
                    sessions INTEGER,
                    train_dates VARCHAR,
                    oos_dates VARCHAR,
                    best_preset VARCHAR,
                    best_oos_pf DOUBLE,
                    best_oos_exp_r DOUBLE,
                    verdict VARCHAR,
                    report_json VARCHAR
                );
                CREATE TABLE IF NOT EXISTS daily_context (
                    trade_date VARCHAR,
                    symbol VARCHAR,
                    prev_close DOUBLE,
                    ema20 DOUBLE,
                    ema50 DOUBLE,
                    trend INTEGER,
                    atr_pct DOUBLE,
                    nifty_trend INTEGER,
                    vix_close DOUBLE,
                    PRIMARY KEY (trade_date, symbol)
                );
                """
            )

    def upsert_bars(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        df = pd.DataFrame(rows)
        with self._lock:
            self._con.register("_bars_in", df)
            self._con.execute(
                """
                INSERT OR REPLACE INTO bars_1m
                SELECT trade_date, ts, symbol, open, high, low, close, volume, vwap, source
                FROM _bars_in
                """
            )
            self._con.unregister("_bars_in")

    def insert_signal(self, sig: dict[str, Any]) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO signals
                (signal_id, ts, symbol, sector, side, setup, score, price, sl, tp, vwap, rvol, rsi, reason, status, ml_prob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    sig["signal_id"],
                    sig["ts"],
                    sig["symbol"],
                    sig["sector"],
                    sig["side"],
                    sig["setup"],
                    float(sig["score"]),
                    float(sig["price"]),
                    float(sig["sl"]),
                    float(sig["tp"]),
                    float(sig["vwap"]),
                    float(sig["rvol"]),
                    float(sig["rsi"]),
                    sig["reason"],
                    sig["status"],
                    float(sig["ml_prob"]) if sig.get("ml_prob") is not None else None,
                ],
            )

    def insert_trade(self, tr: dict[str, Any]) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO trades
                (trade_id, trade_date, symbol, sector, side, qty, mode, setup,
                 entry_ts, exit_ts, entry_price, exit_price, sl, tp,
                 gross_pnl, charges, net_pnl, r_multiple, exit_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    tr["trade_id"],
                    tr["trade_date"],
                    tr["symbol"],
                    tr["sector"],
                    tr["side"],
                    int(tr["qty"]),
                    tr["mode"],
                    tr["setup"],
                    tr["entry_ts"],
                    tr["exit_ts"],
                    float(tr["entry_price"]),
                    float(tr["exit_price"]),
                    float(tr["sl"]),
                    float(tr["tp"]),
                    float(tr["gross_pnl"]),
                    float(tr["charges"]),
                    float(tr["net_pnl"]),
                    float(tr["r_multiple"]),
                    tr["exit_reason"],
                ],
            )

    def log_event(self, event_id: str, ts: datetime, level: str, category: str, message: str) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO events (event_id, ts, level, category, message) VALUES (?, ?, ?, ?, ?)",
                [event_id, ts, level, category, message],
            )

    def insert_snapshot(
        self,
        ts: datetime,
        trade_date: str,
        equity: float,
        realized_pnl: float,
        unrealized_pnl: float,
        open_positions: int,
        mode: str,
    ) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT INTO snapshots
                (ts, trade_date, equity, realized_pnl, unrealized_pnl, open_positions, mode)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [ts, trade_date, float(equity), float(realized_pnl), float(unrealized_pnl), int(open_positions), mode],
            )

    def recent_signals(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock:
            df = self._con.execute(
                "SELECT * FROM signals ORDER BY ts DESC LIMIT ?", [limit]
            ).df()
        return _records(df)

    def recent_trades(self, limit: int = 100, trade_date: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if trade_date:
                df = self._con.execute(
                    "SELECT * FROM trades WHERE trade_date = ? ORDER BY exit_ts DESC LIMIT ?",
                    [trade_date, limit],
                ).df()
            else:
                df = self._con.execute(
                    "SELECT * FROM trades ORDER BY exit_ts DESC LIMIT ?", [limit]
                ).df()
        return _records(df)

    def recent_events(self, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock:
            df = self._con.execute(
                "SELECT * FROM events ORDER BY ts DESC LIMIT ?", [limit]
            ).df()
        return _records(df)

    def equity_curve(self, trade_date: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            if trade_date:
                df = self._con.execute(
                    "SELECT * FROM snapshots WHERE trade_date = ? ORDER BY ts ASC LIMIT ?",
                    [trade_date, limit],
                ).df()
            else:
                df = self._con.execute(
                    "SELECT * FROM snapshots ORDER BY ts ASC LIMIT ?", [limit]
                ).df()
        return _records(df)

    def upsert_bars_5m_hist(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        df = pd.DataFrame(rows)[
            ["trade_date", "ts", "symbol", "open", "high", "low", "close", "volume", "prev_close", "source"]
        ]
        with self._lock:
            self._con.register("_b5m_in", df)
            self._con.execute(
                """
                INSERT OR REPLACE INTO bars_5m_hist
                SELECT trade_date, ts, symbol, open, high, low, close, volume, prev_close, source
                FROM _b5m_in
                """
            )
            self._con.unregister("_b5m_in")

    def load_bars_5m_hist(self) -> pd.DataFrame:
        with self._lock:
            return self._con.execute(
                "SELECT * FROM bars_5m_hist ORDER BY trade_date ASC, symbol ASC, ts ASC"
            ).df()

    def bars_5m_summary(self) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT symbol), COUNT(DISTINCT trade_date),
                       MIN(trade_date), MAX(trade_date)
                FROM bars_5m_hist
                """
            ).fetchone()
        return {
            "rows": int(row[0] or 0),
            "symbols": int(row[1] or 0),
            "sessions": int(row[2] or 0),
            "first_date": row[3] or "",
            "last_date": row[4] or "",
        }

    def insert_ml_run(self, doc: dict[str, Any]) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO ml_runs
                (run_id, ts, model_name, artifact_path, samples, sessions,
                 oos_auc, oos_brier, unfilt_win_rate, unfilt_pf, unfilt_exp_r,
                 filt_trades, filt_win_rate, filt_pf, filt_exp_r, threshold)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    doc["run_id"],
                    doc["ts"],
                    doc["model_name"],
                    doc["artifact_path"],
                    int(doc["samples"]),
                    int(doc["sessions"]),
                    float(doc["oos_auc"]),
                    float(doc["oos_brier"]),
                    float(doc["unfilt_win_rate"]),
                    float(doc["unfilt_pf"]),
                    float(doc["unfilt_exp_r"]),
                    int(doc["filt_trades"]),
                    float(doc["filt_win_rate"]),
                    float(doc["filt_pf"]),
                    float(doc["filt_exp_r"]),
                    float(doc["threshold"]),
                ],
            )

    def recent_ml_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            df = self._con.execute("SELECT * FROM ml_runs ORDER BY ts DESC LIMIT ?", [limit]).df()
        return _records(df)

    def insert_edge_run(self, doc: dict[str, Any]) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO edge_lab_runs
                (run_id, ts, sessions, train_dates, oos_dates, best_preset,
                 best_oos_pf, best_oos_exp_r, verdict, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    doc["run_id"],
                    doc["ts"],
                    int(doc["sessions"]),
                    doc["train_dates"],
                    doc["oos_dates"],
                    doc["best_preset"],
                    float(doc["best_oos_pf"]),
                    float(doc["best_oos_exp_r"]),
                    doc["verdict"],
                    doc["report_json"],
                ],
            )

    def latest_edge_run(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute(
                "SELECT report_json FROM edge_lab_runs ORDER BY ts DESC LIMIT 1"
            ).fetchone()
        if not row or not row[0]:
            return None
        import json
        return json.loads(row[0])

    def upsert_daily_context(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        df = pd.DataFrame(rows)[
            ["trade_date", "symbol", "prev_close", "ema20", "ema50", "trend", "atr_pct", "nifty_trend", "vix_close"]
        ]
        with self._lock:
            self._con.register("_dc_in", df)
            self._con.execute(
                """
                INSERT OR REPLACE INTO daily_context
                SELECT trade_date, symbol, prev_close, ema20, ema50, trend, atr_pct, nifty_trend, vix_close
                FROM _dc_in
                """
            )
            self._con.unregister("_dc_in")

    def load_daily_context(self) -> pd.DataFrame:
        with self._lock:
            return self._con.execute(
                "SELECT * FROM daily_context ORDER BY trade_date ASC, symbol ASC"
            ).df()

    def latest_market_regime(self) -> dict[str, Any]:
        with self._lock:
            row = self._con.execute(
                """
                SELECT trade_date, nifty_trend, vix_close
                FROM daily_context
                ORDER BY trade_date DESC
                LIMIT 1
                """
            ).fetchone()
        if not row:
            return {"available": False, "trade_date": "", "nifty_trend": 0, "vix_close": None}
        return {
            "available": True,
            "trade_date": row[0],
            "nifty_trend": int(row[1] or 0),
            "vix_close": round(float(row[2]), 2) if row[2] is not None else None,
        }

    def stats(self) -> dict[str, int]:
        with self._lock:
            bars = self._con.execute("SELECT COUNT(*) FROM bars_1m").fetchone()[0]
            bars5m = self._con.execute("SELECT COUNT(*) FROM bars_5m_hist").fetchone()[0]
            signals = self._con.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
            trades = self._con.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
            events = self._con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        return {"bars_1m": bars, "bars_5m_hist": bars5m, "signals": signals, "trades": trades, "events": events}

    def close(self) -> None:
        with self._lock:
            self._con.close()


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return out.to_dict(orient="records")
