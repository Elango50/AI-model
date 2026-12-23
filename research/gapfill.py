"""Fill holes in the daily-bar store when Yahoo's daily feed skips a session (it did for 22 Dec 2026: the index and
23 stocks). A hole makes swing analysis run on stale bars. Sources, in order of trust:
  1. stocks    -> the maintained 5-minute store (market_data.duckdb), aggregated to a daily bar
  2. benchmark -> Yahoo's *intraday* index series, which stays complete when its daily series has a hole
Only complete sessions are used, only missing dates are inserted (never overwrites), and Yahoo's own daily bar
replaces a filled one the next time it publishes it (refresh upserts)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd

from signals import corp_actions
from .data import BENCH, BENCH_NAME, _con

FULL_SESSION_BARS = 70            # an NSE session is 75 five-minute bars


def _agg(g: pd.DataFrame) -> dict[str, float]:
    g = g.sort_values("ts")
    return {"open": float(g["open"].iloc[0]), "high": float(g["high"].max()), "low": float(g["low"].min()),
            "close": float(g["close"].iloc[-1]), "volume": float(g["volume"].sum())}


def _yahoo_index_5m() -> pd.DataFrame:
    import yfinance as yf
    d = yf.download(BENCH, period="30d", interval="5m", progress=False, auto_adjust=True)
    if d is None or d.empty:
        return pd.DataFrame()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]
    d = d.reset_index()
    tcol = d.columns[0]
    out = pd.DataFrame({"ts": pd.to_datetime(d[tcol]), "open": d["Open"], "high": d["High"], "low": d["Low"],
                        "close": d["Close"], "volume": d["Volume"].fillna(0)})
    out["trade_date"] = out["ts"].dt.strftime("%Y-%m-%d")
    return out.dropna(subset=["close"])


def fill_gaps(*, db_path: Path | None = None, market_path: Path | None = None, lookback_days: int = 30,
              index_fetcher: Callable[[], pd.DataFrame] | None = None) -> dict[str, Any]:
    from feeds.scrip_master import MARKET_DB_PATH, market_db_conn
    mp = Path(market_path) if market_path else MARKET_DB_PATH
    res = {"stocks_filled": 0, "index_filled": 0, "dates": []}
    con = _con(db_path)
    try:
        have = con.execute("SELECT symbol, strftime(d,'%Y-%m-%d') AS d FROM daily_bars WHERE d >= (SELECT max(d) FROM daily_bars) - ? * INTERVAL 1 DAY",
                           [lookback_days + 15]).df()
        known = {(r.symbol, r.d) for r in have.itertuples()}
        rows: list[dict[str, Any]] = []
        if mp.exists():
            with market_db_conn(mp, read_only=True) as m:
                bars = m.execute("""SELECT symbol, trade_date, candle_close_ist AS ts, open, high, low, close, volume FROM bars_5m
                                    WHERE trade_date IN (SELECT DISTINCT trade_date FROM bars_5m ORDER BY 1 DESC LIMIT ?)""", [lookback_days]).df()
            for (sym, td), g in bars.groupby(["symbol", "trade_date"]):
                if len(g) < FULL_SESSION_BARS or (sym, td) in known:
                    continue
                if not any(s == sym for s, _ in known):            # symbol not in the daily store at all: not our job
                    continue
                a = _agg(g)
                f = 1.0                                           # daily store is split-adjusted; the 5m store is not
                for ex, ratio in corp_actions.split_map(sym).items():
                    if ex > td:
                        f *= ratio
                for k in ("open", "high", "low", "close"):
                    a[k] /= f
                a["volume"] *= f
                rows.append({"symbol": sym, "d": pd.Timestamp(td), **a})
                res["stocks_filled"] += 1
        idx = (index_fetcher or _yahoo_index_5m)()
        if idx is not None and not idx.empty:
            for td, g in idx.groupby("trade_date"):
                if len(g) >= FULL_SESSION_BARS and (BENCH_NAME, td) not in known and any(s == BENCH_NAME for s, _ in known):
                    rows.append({"symbol": BENCH_NAME, "d": pd.Timestamp(td), **_agg(g)})
                    res["index_filled"] += 1
        if rows:
            df = pd.DataFrame(rows)
            con.execute("INSERT OR IGNORE INTO daily_bars SELECT symbol, d, open, high, low, close, volume FROM df")
            res["dates"] = sorted({str(r["d"].date()) for r in rows})
    finally:
        con.close()
    return res
