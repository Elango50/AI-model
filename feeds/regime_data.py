"""Higher-timeframe regime loader (`^NSEI`, `^INDIAVIX`, and configured-universe daily OHLC).

CRITICAL: Every row stored for `trade_date = D` contains indicators computed STRICTLY
from completed daily sessions BEFORE `D` (shifted by 1 trading day) — zero lookahead bias.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from core.storage import DuckStore

from .real_data import _extract_symbol_frame, yf_ticker


def _daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    for c in ("high", "low", "close"):
        if c not in out.columns:
            return pd.DataFrame()
    out = out[["high", "low", "close"]].dropna().sort_index()
    if len(out) < 25:
        return pd.DataFrame()

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()
    prev_c = close.shift(1).fillna(close)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr_pct"] = (out["atr14"] / close.replace(0, np.nan)) * 100.0
    out["trend"] = np.where(close > out["ema20"], 1, -1)

    # Strictly lag by 1 session so row for date D only sees data known BEFORE 09:15 IST on date D!
    lagged = pd.DataFrame(
        {
            "prev_close": close.shift(1),
            "ema20": out["ema20"].shift(1),
            "ema50": out["ema50"].shift(1),
            "trend": out["trend"].shift(1),
            "atr_pct": out["atr_pct"].shift(1),
        },
        index=pd.to_datetime(out.index).strftime("%Y-%m-%d"),
    ).dropna()
    return lagged


def fetch_and_store_daily_context(
    store: DuckStore,
    symbols: list[str],
    *,
    period: str = "1y",
) -> dict[str, Any]:
    """Download daily OHLC for ^NSEI, ^INDIAVIX, and configured stocks; persist lagged context."""
    # 1) Index + India VIX
    idx_raw = yf.download(
        ["^NSEI", "^INDIAVIX"],
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    nifty_df = _daily_indicators(_extract_symbol_frame(idx_raw, "^NSEI", False))
    nifty_trend_map = nifty_df["trend"].astype(int).to_dict() if not nifty_df.empty else {}

    vix_raw = _extract_symbol_frame(idx_raw, "^INDIAVIX", False)
    vix_map: dict[str, float] = {}
    if vix_raw is not None and not vix_raw.empty:
        vc = {str(c).strip().lower(): c for c in vix_raw.columns}
        if "close" in vc:
            s = vix_raw[vc["close"]].dropna().sort_index().shift(1).dropna()
            vix_map = {pd.Timestamp(k).strftime("%Y-%m-%d"): round(float(v), 2) for k, v in s.items()}

    # 2) Configured universe constituents
    tickers = [yf_ticker(s) for s in symbols]
    raw_stocks = yf.download(
        tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    rows: list[dict[str, Any]] = []
    loaded = 0
    for sym, tk in zip(symbols, tickers):
        ind = _daily_indicators(_extract_symbol_frame(raw_stocks, tk, len(tickers) == 1))
        if ind.empty:
            continue
        loaded += 1
        # Keep most recent 120 sessions per stock to keep DuckDB compact and fast
        for td, r in ind.tail(120).iterrows():
            rows.append(
                {
                    "trade_date": td,
                    "symbol": sym,
                    "prev_close": round(float(r["prev_close"]), 2),
                    "ema20": round(float(r["ema20"]), 2),
                    "ema50": round(float(r["ema50"]), 2),
                    "trend": int(r["trend"]),
                    "atr_pct": round(float(r["atr_pct"]), 3),
                    "nifty_trend": int(nifty_trend_map.get(td, 0)),
                    "vix_close": float(vix_map[td]) if td in vix_map else None,
                }
            )

    if not rows:
        return {"ok": False, "error": "No daily context rows produced"}

    store.upsert_daily_context(rows)
    regime = store.latest_market_regime()
    return {
        "ok": True,
        "symbols_loaded": loaded,
        "rows_written": len(rows),
        "latest_regime": regime,
    }
