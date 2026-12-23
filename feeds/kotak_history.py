"""Kotak 5-minute history backfill using an ALREADY CONNECTED bridge (no second login, no extra TOTP)."""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd
import pytz

from feeds.historical_loader import _connect
from feeds.scrip_master import MARKET_DB_LOCK, bump_market_db_version

IST_TZ = pytz.timezone("Asia/Kolkata")


def chunks(start_dt: datetime, end_dt: datetime, chunk_days: int = 30) -> list[tuple[str, str]]:
    out, cur = [], start_dt
    while cur <= end_dt:
        nxt = min(end_dt, cur + timedelta(days=chunk_days - 1))
        out.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + timedelta(days=1)
    return out


def run(bridge: Any, symbols: list[str], end_dt: datetime, days: int, *, pace: float = 0.85, chunk_days: int = 30,
        progress: Callable[[str, int, int, int], None] | None = None, should_stop: Callable[[], bool] = lambda: False) -> dict[str, Any]:
    start_dt = end_dt - timedelta(days=max(30, days))
    windows = chunks(start_dt, end_dt, max(7, min(60, chunk_days)))
    total_rows, done, failed = 0, 0, []
    for idx, sym in enumerate(symbols, start=1):
        if should_stop():
            break
        tok = bridge.sym2tok.get(sym)
        if not tok:
            continue
        sym_rows: list[dict[str, Any]] = []
        for f_d, t_d in windows:
            backoff = 2.0
            for attempt in range(4):
                try:
                    r = bridge.client.historical_data(neosymbol=f"{bridge.segment}|{tok}", interval="5min", from_date=f_d, to_date=t_d)
                    if bridge._session_dead(r):
                        return {"ok": False, "error": "Kotak session expired - log in again", "rows": total_rows, "symbols_done": done, "response": str(r)[:200]}
                    candles = r.get("data", {}).get("candles") if isinstance(r, dict) else None
                    if not candles:
                        if bridge._rate_limited(r):
                            time.sleep(backoff); backoff *= 2.0; continue
                        break
                    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
                    ts_idx = pd.to_datetime(df.pop("ts"), utc=False)
                    ts_idx = ts_idx.dt.tz_localize(IST_TZ) if ts_idx.dt.tz is None else ts_idx.dt.tz_convert(IST_TZ)
                    df.index = ts_idx
                    mins = df.index.hour * 60 + df.index.minute
                    df = df[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
                    # the 09:15 candle's open can be the auction price, outside the continuous high/low: widen the range
                    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
                    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
                    for ts, row in df.iterrows():
                        sym_rows.append({"trade_date": ts.strftime("%Y-%m-%d"), "candle_close_ist": (ts + pd.Timedelta(minutes=5)).to_pydatetime().replace(tzinfo=None),
                                         "symbol": sym, "open": round(float(row["open"]), 2), "high": round(float(row["high"]), 2),
                                         "low": round(float(row["low"]), 2), "close": round(float(row["close"]), 2),
                                         "volume": round(float(row["volume"]), 0), "source": "KOTAK_5M"})
                    break
                except Exception as e:
                    if "429" in str(e) or "rate" in str(e).lower():
                        time.sleep(backoff); backoff *= 2.0; continue
                    failed.append(f"{sym} {f_d}: {str(e)[:60]}")
                    break
            time.sleep(pace)
        if sym_rows:
            df_in = pd.DataFrame(sym_rows).drop_duplicates(subset=["symbol", "candle_close_ist"], keep="last")
            with MARKET_DB_LOCK:
                con = _connect()
                try:
                    con.register("_kb_in", df_in)
                    con.execute("INSERT OR REPLACE INTO bars_5m SELECT * FROM _kb_in")
                    con.unregister("_kb_in")
                finally:
                    con.close()
                    bump_market_db_version()
            total_rows += len(df_in)
        done += 1
        if progress:
            progress(sym, idx, len(symbols), total_rows)
    return {"ok": True, "rows": total_rows, "symbols_done": done, "failed": failed[:10]}
