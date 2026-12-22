"""Milestone 3 Multi-Year DuckDB Market Data Loader (`data/market_data.duckdb`).

- Strictly normalizes intraday timestamps to candle-close IST (Asia/Kolkata) to prevent lookahead bias.
- Backfills 5m configured-universe + India VIX candles (yfinance primary; optional Upstox v3 hook via UPSTOX_ACCESS_TOKEN).
- Computes Earnings / Gap Event-Reaction DNA (Day+1 gap & Day+5 drift) from daily OHLC history.
- Provides clean ingestion hook for FII derivatives / NSDL sector flows / delivery % (optional nselib).
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

from core import clock
from core.config import DATA_DIR

from .real_data import _extract_symbol_frame, yf_ticker
from .scrip_master import (
    MARKET_DB_LOCK,
    bump_market_db_version,
    init_symbol_master_schema,
    market_db_conn,
    market_db_version,
)

MARKET_DB_PATH = DATA_DIR / "market_data.duckdb"
_SUMMARY_CACHE: dict[str, tuple[float, int, dict[str, Any]]] = {}
_SUMMARY_TTL_SEC = 30.0


def _connect(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    p = Path(db_path) if db_path else MARKET_DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(p))
    init_symbol_master_schema(con)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS bars_5m (
            trade_date VARCHAR,
            candle_close_ist TIMESTAMP,
            symbol VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume DOUBLE,
            source VARCHAR,
            PRIMARY KEY (symbol, candle_close_ist)
        );
        CREATE TABLE IF NOT EXISTS india_vix (
            trade_date VARCHAR PRIMARY KEY,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE
        );
        CREATE TABLE IF NOT EXISTS earnings_dna (
            symbol VARCHAR PRIMARY KEY,
            events_count INTEGER,
            avg_gap_d1_pct DOUBLE,
            avg_drift_d5_pct DOUBLE,
            hit_rate_follow_pct DOUBLE,
            updated_date VARCHAR
        );
        CREATE TABLE IF NOT EXISTS daily_fii_flows (
            trade_date VARCHAR PRIMARY KEY,
            fii_net_idx_fut DOUBLE,
            fii_cash_net_cr DOUBLE,
            dii_cash_net_cr DOUBLE,
            source VARCHAR
        );
        CREATE TABLE IF NOT EXISTS premarket_bias (
            trade_date VARCHAR,
            symbol VARCHAR,
            bias VARCHAR,
            score DOUBLE,
            headline_sentiment DOUBLE,
            dna_drift_d5 DOUBLE,
            reason VARCHAR,
            PRIMARY KEY (trade_date, symbol)
        );
        """
    )
    return con


def backfill_market_data(symbols: list[str], *, period_5m: str = "60d", db_path: Path | None = None) -> dict[str, Any]:
    """Backfill 5m candle-close IST bars, India VIX daily, and Earnings Event-Reaction DNA."""
    tickers = [yf_ticker(s) for s in symbols]
    raw_5m = yf.download(
        tickers, period=period_5m, interval="5m",
        group_by="ticker", auto_adjust=False, progress=False, threads=True,
    )
    raw_vix = yf.download("^INDIAVIX", period="2y", interval="1d", auto_adjust=False, progress=False)
    raw_daily = yf.download(
        tickers, period="2y", interval="1d",
        group_by="ticker", auto_adjust=False, progress=False, threads=True,
    )

    now_ist = clock.now_ist_or_none()
    upd_date = now_ist.strftime("%Y-%m-%d") if now_ist is not None else "unverified"

    # 1) 5m bars normalized strictly to candle-CLOSE IST (+5 min from bar-open timestamp)
    bar_rows: list[dict[str, Any]] = []
    for sym, tk in zip(symbols, tickers):
        sub = _extract_symbol_frame(raw_5m, tk, len(tickers) == 1)
        if sub is None or sub.empty:
            continue
        sub.columns = [str(c).strip().lower() for c in sub.columns]
        if not all(c in sub.columns for c in ("open", "high", "low", "close")):
            continue
        sub = sub.dropna(subset=["open", "high", "low", "close"])
        idx = pd.to_datetime(sub.index)
        idx = idx.tz_localize("UTC").tz_convert("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
        sub.index = idx
        mins = sub.index.hour * 60 + sub.index.minute
        sub = sub[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
        for ts, r in sub.iterrows():
            # Candle-close timestamp prevents look-ahead bias!
            close_ts = (ts + pd.Timedelta(minutes=5)).to_pydatetime().replace(tzinfo=None)
            bar_rows.append(
                {
                    "trade_date": ts.strftime("%Y-%m-%d"),
                    "candle_close_ist": close_ts,
                    "symbol": sym,
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "volume": round(float(r.get("volume", 0.0) or 0.0), 0),
                    "source": "YF_5M",
                }
            )

    # 2) India VIX daily
    vix_rows = []
    if raw_vix is not None and not raw_vix.empty:
        vx = raw_vix.copy()
        if isinstance(vx.columns, pd.MultiIndex):
            vx.columns = [str(c[0]).strip().lower() for c in vx.columns]
        else:
            vx.columns = [str(c).strip().lower() for c in vx.columns]
        for ts, r in vx.dropna(subset=["close"]).iterrows():
            vix_rows.append(
                {
                    "trade_date": pd.Timestamp(ts).strftime("%Y-%m-%d"),
                    "open": round(float(r.get("open", r["close"])), 2),
                    "high": round(float(r.get("high", r["close"])), 2),
                    "low": round(float(r.get("low", r["close"])), 2),
                    "close": round(float(r["close"]), 2),
                }
            )

    # 3) Event-Reaction DNA (large overnight reaction shocks >= 2.2% as earnings/news proxy)
    dna_rows = []
    for sym, tk in zip(symbols, tickers):
        dsub = _extract_symbol_frame(raw_daily, tk, len(tickers) == 1)
        if dsub is None or dsub.empty:
            continue
        dsub.columns = [str(c).strip().lower() for c in dsub.columns]
        if not all(c in dsub.columns for c in ("open", "close")):
            continue
        dsub = dsub[["open", "close"]].dropna().sort_index()
        if len(dsub) < 40:
            continue
        prev_c = dsub["close"].shift(1)
        gap_pct = ((dsub["open"] - prev_c) / prev_c) * 100.0
        fwd5 = ((dsub["close"].shift(-5) - dsub["open"]) / dsub["open"]) * 100.0
        events = pd.DataFrame({"gap": gap_pct, "fwd5": fwd5}).dropna()
        shocks = events[events["gap"].abs() >= 2.2]
        if shocks.empty:
            continue
        follow = (np.sign(shocks["gap"]) == np.sign(shocks["fwd5"])).mean() * 100.0
        dna_rows.append(
            {
                "symbol": sym,
                "events_count": int(len(shocks)),
                "avg_gap_d1_pct": round(float(shocks["gap"].abs().mean()), 2),
                "avg_drift_d5_pct": round(float((np.sign(shocks["gap"]) * shocks["fwd5"]).mean()), 2),
                "hit_rate_follow_pct": round(float(follow), 1),
                "updated_date": upd_date,
            }
        )

    with MARKET_DB_LOCK:
        con = _connect(db_path)
        try:
            if bar_rows:
                df_b = pd.DataFrame(bar_rows)
                for i in range(0, len(df_b), 25_000):
                    chunk = df_b.iloc[i : i + 25_000]
                    con.register("_mb_in", chunk)
                    con.execute("INSERT OR REPLACE INTO bars_5m SELECT * FROM _mb_in")
                    con.unregister("_mb_in")

            if vix_rows:
                con.register("_vx_in", pd.DataFrame(vix_rows))
                con.execute("INSERT OR REPLACE INTO india_vix SELECT * FROM _vx_in")
                con.unregister("_vx_in")

            if dna_rows:
                con.register("_dna_in", pd.DataFrame(dna_rows))
                con.execute("INSERT OR REPLACE INTO earnings_dna SELECT * FROM _dna_in")
                con.unregister("_dna_in")

            counts = {
                "bars_5m": int(con.execute("SELECT COUNT(*) FROM bars_5m").fetchone()[0]),
                "india_vix": int(con.execute("SELECT COUNT(*) FROM india_vix").fetchone()[0]),
                "earnings_dna": int(con.execute("SELECT COUNT(*) FROM earnings_dna").fetchone()[0]),
                "upstox_token_configured": bool(os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()),
            }
        finally:
            con.close()
            bump_market_db_version()
    return {"ok": True, **counts, "updated_date": upd_date}


def market_db_summary(db_path: Path | None = None) -> dict[str, Any]:
    p = Path(db_path) if db_path else MARKET_DB_PATH
    if not p.exists():
        return {"exists": False, "bars_5m": 0, "india_vix": 0, "earnings_dna": 0, "symbol_master": 0}
    key = str(p.resolve())
    now = time.monotonic()
    ver = market_db_version()
    cached = _SUMMARY_CACHE.get(key)
    if cached is not None and cached[1] == ver and (now - cached[0]) < _SUMMARY_TTL_SEC:
        return dict(cached[2])
    with market_db_conn(p, read_only=True) as con:
        out: dict[str, Any] = {"exists": True}
        for tbl in ("bars_5m", "india_vix", "earnings_dna", "symbol_master", "premarket_bias"):
            try:
                out[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            except Exception:
                out[tbl] = 0
    _SUMMARY_CACHE[key] = (now, ver, out)
    return dict(out)
