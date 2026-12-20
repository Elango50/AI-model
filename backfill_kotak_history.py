"""Resumable Off-Peak Kotak Neo 12-Month 5m Backfill CLI (`backfill_kotak_history.py`).

Pulls real NSE `5min` candles from Kotak Neo Historical REST into `data/market_data.duckdb`
normalized strictly to candle-CLOSE IST (+5m), with gentle pacing and exponential HTTP 429
backoff so you can expand beyond the 60-day yfinance limit without hitting rate bans.

Usage (off-peak / weekend, prompts for TOTP):
    D:\\AI-Model\\.venv\\Scripts\\python.exe backfill_kotak_history.py --days 365
    D:\\AI-Model\\.venv\\Scripts\\python.exe backfill_kotak_history.py --days 180 --retrain
"""
from __future__ import annotations

import argparse
import getpass
import time
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import pytz

from core import clock
from core.config import load_universe
from feeds.broker_bridge import KotakNeoV3Bridge
from feeds.historical_loader import _connect
from feeds.scrip_master import MARKET_DB_LOCK, bump_market_db_version

IST_TZ = pytz.timezone("Asia/Kolkata")


def _chunks(start_dt: datetime, end_dt: datetime, chunk_days: int = 30) -> list[tuple[str, str]]:
    out = []
    cur = start_dt
    while cur <= end_dt:
        nxt = min(end_dt, cur + timedelta(days=chunk_days - 1))
        out.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        cur = nxt + timedelta(days=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Resumable Kotak Neo 5m historical backfill -> DuckDB")
    ap.add_argument("--days", type=int, default=365, help="Calendar days back to fetch (default: 365)")
    ap.add_argument("--pace", type=float, default=0.85, help="Seconds between API calls (default: 0.85)")
    ap.add_argument("--chunk-days", type=int, default=30, help="Days per REST request (default: 30)")
    ap.add_argument("--retrain", action="store_true", help="Retrain Triple-Barrier Dual-Head ML when done")
    args = ap.parse_args()

    if not clock.sync():
        raise SystemExit("ERROR: Online IST clock unverified — aborting.")
    now_ist = clock.now_ist_or_none().astimezone(IST_TZ).replace(tzinfo=None)
    end_dt = now_ist - timedelta(days=1) if now_ist.weekday() < 5 else now_ist
    start_dt = end_dt - timedelta(days=max(30, args.days))
    windows = _chunks(start_dt, end_dt, max(7, min(60, args.chunk_days)))

    totp = getpass.getpass("Enter 6-digit Kotak TOTP (hidden): ").strip()
    universe = load_universe()
    symbols = [u.symbol for u in universe]

    bridge = KotakNeoV3Bridge(segment="nse_cm")
    bridge.login(totp=totp)
    missing = bridge.load_tokens_from_scrip_master(symbols)
    print(f"Connected. Mapped {len(bridge.sym2tok)}/{len(symbols)} tokens (missing={missing}). Windows={len(windows)}")

    total_rows = 0
    for idx, sym in enumerate(symbols, start=1):
        tok = bridge.sym2tok.get(sym)
        if not tok:
            continue
        sym_rows: list[dict[str, Any]] = []
        for f_d, t_d in windows:
            backoff = 2.0
            for attempt in range(4):
                try:
                    r = bridge.client.historical_data(
                        neosymbol=f"{bridge.segment}|{tok}",
                        interval="5min",
                        from_date=f_d,
                        to_date=t_d,
                    )
                    candles = r.get("data", {}).get("candles") if isinstance(r, dict) else None
                    if not candles:
                        break
                    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
                    ts_idx = pd.to_datetime(df.pop("ts"), utc=False)
                    ts_idx = ts_idx.dt.tz_localize(IST_TZ) if ts_idx.dt.tz is None else ts_idx.dt.tz_convert(IST_TZ)
                    df.index = ts_idx
                    mins = df.index.hour * 60 + df.index.minute
                    df = df[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
                    for ts, row in df.iterrows():
                        close_ts = (ts + pd.Timedelta(minutes=5)).to_pydatetime().replace(tzinfo=None)
                        sym_rows.append(
                            {
                                "trade_date": ts.strftime("%Y-%m-%d"),
                                "candle_close_ist": close_ts,
                                "symbol": sym,
                                "open": round(float(row["open"]), 2),
                                "high": round(float(row["high"]), 2),
                                "low": round(float(row["low"]), 2),
                                "close": round(float(row["close"]), 2),
                                "volume": round(float(row["volume"]), 0),
                                "source": "KOTAK_5M",
                            }
                        )
                    break
                except Exception as e:
                    msg = str(e)
                    if "429" in msg or "rate" in msg.lower():
                        print(f"  [429] {sym} {f_d}..{t_d} retry {attempt+1}/4 sleep {backoff:.1f}s")
                        time.sleep(backoff)
                        backoff *= 2.0
                        continue
                    print(f"  [WARN] {sym} {f_d}..{t_d}: {msg[:80]}")
                    break
            time.sleep(args.pace)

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
        print(f"[{idx:02d}/{len(symbols)}] {sym:10s} saved={len(sym_rows):5d} (total={total_rows})")

    print(f"Backfill complete: {total_rows} rows inserted/updated into data/market_data.duckdb")
    if args.retrain:
        from engines.triple_barrier_ml import train_triple_barrier_pipeline
        print("Retraining Triple-Barrier Dual-Head ML...")
        rep = train_triple_barrier_pipeline(symbols=symbols)
        print("Promotion:", rep.get("promotion_status"), "OOS AUC:", rep.get("oos_auc"), "Best OOS:", rep.get("best_filtered_oos"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
