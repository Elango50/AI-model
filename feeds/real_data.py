"""Real NSE market data loader using yfinance + Kotak Neo historical_data.

- Uses verified IST market timestamps strictly (no local PC timezone assumptions).
- Filters all intraday bars to NSE cash regular session (09:15 <= HH:MM < 15:30 IST).
- Uses official previous daily close from yfinance daily endpoint for accurate % change.
- Falls back gracefully per symbol if a single ticker is renamed or temporarily empty.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
import yfinance as yf

from core.clock import IST

log = logging.getLogger("cockpit.real_data")


def yf_ticker(sym: str) -> str:
    return f"{sym.strip().upper()}.NS"


def _compute_vwap(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pv = 0.0
    vv = 0.0
    for b in bars:
        tp = (b["high"] + b["low"] + b["close"]) / 3.0
        v = b["volume"]
        pv += tp * v
        vv += v
        b["vwap"] = round(pv / vv, 2) if vv > 0 else round(b["close"], 2)
    return bars


def _extract_symbol_frame(raw: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if single:
        return raw.copy()
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            return raw[ticker].copy()
        if ticker in raw.columns.get_level_values(1):
            return raw.xs(ticker, level=1, axis=1).copy()
        return pd.DataFrame()
    return raw.copy()


def _normalize_intraday(df: pd.DataFrame, sym: str, source: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    needed = ("open", "high", "low", "close")
    if any(c not in out.columns for c in needed):
        return pd.DataFrame()
    if "volume" not in out.columns:
        out["volume"] = 0.0
    out = out[["open", "high", "low", "close", "volume"]].dropna(subset=list(needed))
    if out.empty:
        return pd.DataFrame()

    idx = pd.to_datetime(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC").tz_convert(IST)
    else:
        idx = idx.tz_convert(IST)
    out.index = idx
    mins = out.index.hour * 60 + out.index.minute
    out = out[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)
    out["symbol"] = sym
    out["source"] = source
    return out


def fetch_yfinance_session(
    symbols: list[str],
    *,
    interval: str = "1m",
    period: str = "5d",
    source_tag: str = "YF_HIST",
) -> dict[str, Any]:
    """Fetch latest real NSE trading session intraday bars + official previous daily close."""
    tickers = [yf_ticker(s) for s in symbols]
    single = len(tickers) == 1

    # 1) Intraday bars (try requested interval first; fallback to 5m if 1m empty)
    used_interval = interval
    raw_intra = yf.download(
        tickers,
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    if (raw_intra is None or raw_intra.empty) and interval == "1m":
        used_interval = "5m"
        raw_intra = yf.download(
            tickers,
            period="10d",
            interval="5m",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )

    # 2) Official daily closes for accurate previous close
    raw_daily = yf.download(
        tickers,
        period="10d",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    per_sym: dict[str, pd.DataFrame] = {}
    session_dates: dict[str, int] = {}
    for sym, tk in zip(symbols, tickers):
        sub = _extract_symbol_frame(raw_intra, tk, single)
        norm = _normalize_intraday(sub, sym, source_tag)
        if not norm.empty:
            per_sym[sym] = norm
            latest_d = norm.index[-1].strftime("%Y-%m-%d")
            session_dates[latest_d] = session_dates.get(latest_d, 0) + 1

    if not session_dates:
        return {
            "ok": False,
            "error": "No real intraday bars returned by yfinance",
            "session_date": "",
            "interval": used_interval,
            "data": {},
            "missing": list(symbols),
        }

    # Pick the dominant latest market session date across configured constituents
    session_date = max(session_dates.keys(), key=lambda d: (d, session_dates[d]))

    data: dict[str, tuple[list[dict[str, Any]], float]] = {}
    missing: list[str] = []

    for sym, tk in zip(symbols, tickers):
        norm = per_sym.get(sym)
        if norm is None or norm.empty:
            missing.append(sym)
            continue
        day_df = norm[norm.index.strftime("%Y-%m-%d") == session_date]
        if day_df.empty:
            # Fall back to symbol's own latest available session if slightly behind
            last_d = norm.index[-1].strftime("%Y-%m-%d")
            day_df = norm[norm.index.strftime("%Y-%m-%d") == last_d]
        if day_df.empty:
            missing.append(sym)
            continue

        # Official previous daily close strictly BEFORE session_date
        prev_close = float(day_df.iloc[0]["open"])
        d_sub = _extract_symbol_frame(raw_daily, tk, single)
        if d_sub is not None and not d_sub.empty:
            dc = {str(c).strip().lower(): c for c in d_sub.columns}
            close_col = dc.get("close")
            if close_col is not None:
                ser = d_sub[close_col].dropna()
                ser_dates = pd.to_datetime(ser.index).strftime("%Y-%m-%d")
                prior = ser[ser_dates < session_date]
                if not prior.empty:
                    prev_close = round(float(prior.iloc[-1]), 2)

        bars: list[dict[str, Any]] = []
        for ts, r in day_df.iterrows():
            ts_naive = ts.to_pydatetime().replace(tzinfo=None)
            bars.append(
                {
                    "trade_date": ts.strftime("%Y-%m-%d"),
                    "ts": ts_naive,
                    "symbol": sym,
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "volume": round(float(r["volume"]), 0),
                    "vwap": round(float(r["close"]), 2),
                    "source": source_tag,
                }
            )
        _compute_vwap(bars)
        data[sym] = (bars, prev_close)

    return {
        "ok": True,
        "session_date": session_date,
        "interval": used_interval,
        "loaded": len(data),
        "missing": missing,
        "data": data,
    }


def fetch_kotak_intraday(
    client: Any,
    segment: str,
    sym2tok: dict[str, str],
    trade_date: str,
    interval: str = "1min",
    pace_s: float = 0.25,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch same-day real intraday candles from Kotak Neo `historical_data`.

    Best-effort helper for live sessions: rate-limits gently and skips symbols
    that return errors or empty payloads so yfinance can fill any gaps.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for sym, tok in sym2tok.items():
        try:
            r = client.historical_data(
                neosymbol=f"{segment}|{tok}",
                interval=interval,
                from_date=trade_date,
                to_date=trade_date,
            )
            candles = r.get("data", {}).get("candles") if isinstance(r, dict) else None
            if not candles:
                continue
            df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
            idx = pd.to_datetime(df.pop("ts"), utc=False)
            if idx.dt.tz is None:
                idx = idx.dt.tz_localize(IST)
            else:
                idx = idx.dt.tz_convert(IST)
            df.index = idx
            mins = df.index.hour * 60 + df.index.minute
            df = df[(mins >= 9 * 60 + 15) & (mins < 15 * 60 + 30)].sort_index()
            if df.empty:
                continue
            bars = []
            for ts, row in df.iterrows():
                bars.append(
                    {
                        "trade_date": trade_date,
                        "ts": ts.to_pydatetime().replace(tzinfo=None),
                        "symbol": sym,
                        "open": round(float(row["open"]), 2),
                        "high": round(float(row["high"]), 2),
                        "low": round(float(row["low"]), 2),
                        "close": round(float(row["close"]), 2),
                        "volume": round(float(row["volume"]), 0),
                        "vwap": round(float(row["close"]), 2),
                        "source": "KOTAK",
                    }
                )
            _compute_vwap(bars)
            out[sym] = bars
        except Exception as e:
            log.debug("Kotak historical_data skipped %s: %s", sym, e)
        if pace_s > 0:
            time.sleep(pace_s)
    return out
