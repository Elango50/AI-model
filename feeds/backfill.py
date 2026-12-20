"""Historical 5-minute NSE bar backfill for Phase 3 ML Meta-Filter training.

Supports:
1. `backfill_yfinance_5m()` — fast 60-day real NSE 5m backfill (zero broker login needed).
2. `backfill_kotak_5m()` — chunked multi-month backfill via Kotak Neo `historical_data`
   when a Kotak session is active.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import yfinance as yf

from core import clock
from core.storage import DuckStore

from .real_data import _extract_symbol_frame, _normalize_intraday, yf_ticker

log = logging.getLogger("cockpit.backfill")


def backfill_yfinance_5m(
    store: DuckStore,
    symbols: list[str],
    *,
    period: str = "60d",
) -> dict[str, Any]:
    """Download multi-session 5m NSE bars + official daily previous closes into DuckDB."""
    tickers = [yf_ticker(s) for s in symbols]
    single = len(tickers) == 1

    raw_5m = yf.download(
        tickers,
        period=period,
        interval="5m",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if raw_5m is None or raw_5m.empty:
        return {"ok": False, "error": "yfinance returned no 5m history"}

    raw_daily = yf.download(
        tickers,
        period="100d",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    all_rows: list[dict[str, Any]] = []
    loaded_syms = 0
    missing: list[str] = []

    for sym, tk in zip(symbols, tickers):
        sub = _extract_symbol_frame(raw_5m, tk, single)
        norm = _normalize_intraday(sub, sym, "YF_5M")
        if norm.empty:
            missing.append(sym)
            continue

        # Map each trade_date -> prior official daily close
        prev_map: dict[str, float] = {}
        d_sub = _extract_symbol_frame(raw_daily, tk, single)
        if d_sub is not None and not d_sub.empty:
            dc = {str(c).strip().lower(): c for c in d_sub.columns}
            close_col = dc.get("close")
            if close_col is not None:
                ser = d_sub[close_col].dropna()
                dates = pd.to_datetime(ser.index).strftime("%Y-%m-%d").tolist()
                vals = [round(float(v), 2) for v in ser.tolist()]
                for i in range(1, len(dates)):
                    prev_map[dates[i]] = vals[i - 1]

        loaded_syms += 1
        for ts, r in norm.iterrows():
            td = ts.strftime("%Y-%m-%d")
            pc = prev_map.get(td, round(float(r["open"]), 2))
            all_rows.append(
                {
                    "trade_date": td,
                    "ts": ts.to_pydatetime().replace(tzinfo=None),
                    "symbol": sym,
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "volume": round(float(r["volume"]), 0),
                    "prev_close": pc,
                    "source": "YF_5M",
                }
            )

    if not all_rows:
        return {"ok": False, "error": "No valid NSE regular-session 5m rows extracted"}

    # Write in chunks to keep DuckDB transactions crisp
    for i in range(0, len(all_rows), 25_000):
        store.upsert_bars_5m_hist(all_rows[i : i + 25_000])

    summary = store.bars_5m_summary()
    return {
        "ok": True,
        "source": "YF_5M",
        "rows_written": len(all_rows),
        "symbols_loaded": loaded_syms,
        "missing": missing,
        "summary": summary,
    }


def backfill_kotak_5m(
    store: DuckStore,
    client: Any,
    segment: str,
    sym2tok: dict[str, str],
    *,
    days: int = 180,
    chunk_days: int = 28,
    pace_s: float = 0.55,
) -> dict[str, Any]:
    """Chunked multi-month 5min historical backfill from Kotak Neo `historical_data`."""
    now = clock.now_ist_or_none()
    if now is None:
        return {"ok": False, "error": "Online IST clock unverified — cannot compute historical range"}

    end_d = now.date()
    start_d = end_d - timedelta(days=days)
    all_rows = 0
    errors = 0

    for sym, tok in sym2tok.items():
        cur_start = start_d
        sym_rows: list[dict[str, Any]] = []
        last_close: float | None = None
        while cur_start <= end_d:
            cur_end = min(end_d, cur_start + timedelta(days=chunk_days - 1))
            try:
                r = client.historical_data(
                    neosymbol=f"{segment}|{tok}",
                    interval="5min",
                    from_date=cur_start.isoformat(),
                    to_date=cur_end.isoformat(),
                )
                candles = r.get("data", {}).get("candles") if isinstance(r, dict) else None
                if candles:
                    df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
                    idx = pd.to_datetime(df.pop("ts"), utc=False)
                    if idx.dt.tz is None:
                        idx = idx.dt.tz_localize(clock.IST)
                    else:
                        idx = idx.dt.tz_convert(clock.IST)
                    df.index = idx
                    mins = df.index.hour * 60 + df.index.minute
                    df = df[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
                    for td, grp in df.groupby(df.index.strftime("%Y-%m-%d")):
                        pc = last_close if last_close is not None else round(float(grp.iloc[0]["open"]), 2)
                        for ts, row in grp.iterrows():
                            sym_rows.append(
                                {
                                    "trade_date": td,
                                    "ts": ts.to_pydatetime().replace(tzinfo=None),
                                    "symbol": sym,
                                    "open": round(float(row["open"]), 2),
                                    "high": round(float(row["high"]), 2),
                                    "low": round(float(row["low"]), 2),
                                    "close": round(float(row["close"]), 2),
                                    "volume": round(float(row["volume"]), 0),
                                    "prev_close": pc,
                                    "source": "KOTAK_5M",
                                }
                            )
                        last_close = round(float(grp.iloc[-1]["close"]), 2)
            except Exception as e:
                errors += 1
                log.debug("Kotak 5m chunk failed %s %s..%s: %s", sym, cur_start, cur_end, e)
            cur_start = cur_end + timedelta(days=1)
            if pace_s > 0:
                time.sleep(pace_s)

        if sym_rows:
            store.upsert_bars_5m_hist(sym_rows)
            all_rows += len(sym_rows)

    return {
        "ok": all_rows > 0,
        "source": "KOTAK_5M",
        "rows_written": all_rows,
        "errors": errors,
        "summary": store.bars_5m_summary(),
    }
