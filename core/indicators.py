"""Vectorized intraday indicators & deterministic setup detector (no LLM on live path)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import StrategyConfig


@dataclass
class SignalCandidate:
    symbol: str
    sector: str
    side: str            # BUY | SELL
    setup: str           # ORB_BRK | VWAP_PULLBACK | MOMENTUM
    score: float         # 0..100
    price: float
    sl: float
    tp: float
    vwap: float
    rvol: float
    rsi: float
    atr: float
    reason: str


def enrich_bars(df: pd.DataFrame, orb_bars: int = 15) -> pd.DataFrame:
    """Add VWAP, EMA9, EMA21, RSI14, ATR14, RVOL, and ORB levels to 1m OHLCV bars."""
    if df.empty:
        return df.copy()

    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float).clip(lower=0.0)

    typical = (high + low + close) / 3.0
    cum_vol = vol.cumsum()
    cum_pv = (typical * vol).cumsum()
    out["vwap"] = np.where(cum_vol > 0, cum_pv / cum_vol, close)

    out["ema9"] = close.ewm(span=9, adjust=False).mean()
    out["ema21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean().clip(lower=close * 0.0005)

    vol_sma = vol.rolling(20, min_periods=5).mean()
    out["rvol"] = np.where(vol_sma > 0, vol / vol_sma, 1.0)

    orb_slice = out.iloc[: max(1, min(orb_bars, len(out)))]
    orb_high = float(orb_slice["high"].max())
    orb_low = float(orb_slice["low"].min())
    out["orb_high"] = orb_high
    out["orb_low"] = orb_low
    return out


def round_tick(price: float, tick: float = 0.05) -> float:
    return round(round(price / tick) * tick, 2)


def evaluate_symbol(
    symbol: str,
    sector: str,
    bars: pd.DataFrame,
    cfg: StrategyConfig,
    prev_close: float | None = None,
    breadth_ratio: float = 0.5,
    orb_bars: int = 15,
    stock_daily_trend: int = 0,
    nifty_daily_trend: int = 0,
) -> tuple[dict[str, Any], SignalCandidate | None]:
    """Compute live snapshot metrics + optional intraday signal candidate for one symbol."""
    if bars.empty or len(bars) < 5:
        return {}, None

    enr = enrich_bars(bars, orb_bars=orb_bars)
    last = enr.iloc[-1]
    prev = enr.iloc[-2]

    close = float(last["close"])
    prev_c = float(prev["close"])
    open_day = float(enr.iloc[0]["open"])
    ref_close = float(prev_close) if prev_close and prev_close > 0 else open_day
    chg_pct = ((close - ref_close) / ref_close) * 100.0 if ref_close > 0 else 0.0

    vwap = float(last["vwap"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    rsi = float(last["rsi"])
    atr = float(last["atr"])
    rvol = float(last["rvol"])
    orb_high = float(last["orb_high"])
    orb_low = float(last["orb_low"])
    day_high = float(enr["high"].max())
    day_low = float(enr["low"].min())
    total_vol = float(enr["volume"].sum())
    vwap_dist_pct = ((close - vwap) / vwap) * 100.0 if vwap > 0 else 0.0

    if close > orb_high:
        orb_state = "ABOVE_ORB"
    elif close < orb_low:
        orb_state = "BELOW_ORB"
    else:
        orb_state = "INSIDE_ORB"

    metrics = {
        "symbol": symbol,
        "sector": sector,
        "ltp": round(close, 2),
        "open": round(open_day, 2),
        "prev_close": round(ref_close, 2),
        "chg_pct": round(chg_pct, 2),
        "high": round(day_high, 2),
        "low": round(day_low, 2),
        "volume": int(total_vol),
        "vwap": round(vwap, 2),
        "vwap_dist_pct": round(vwap_dist_pct, 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "rsi": round(rsi, 1),
        "atr": round(atr, 2),
        "rvol": round(rvol, 2),
        "orb_high": round(orb_high, 2),
        "orb_low": round(orb_low, 2),
        "orb_state": orb_state,
        "bars": len(enr),
    }

    if len(enr) < max(orb_bars + 1, 5):
        return metrics, None

    stop_dist = max(atr * cfg.atr_stop_mult, close * 0.0022)
    candidate: SignalCandidate | None = None

    # 1) Opening Range Breakout
    if cfg.orb_breakout_enabled and rvol >= cfg.min_rvol:
        if close > orb_high and prev_c <= orb_high * 1.0015 and close > vwap and ema9 > ema21:
            score = _score(
                base=60.0,
                rvol=rvol,
                trend_aligned=True,
                breadth_aligned=breadth_ratio >= 0.45,
                rsi=rsi,
                side="BUY",
            )
            if score >= cfg.min_signal_score:
                sl = round_tick(close - stop_dist)
                tp = round_tick(close + stop_dist * cfg.rr_target)
                candidate = SignalCandidate(
                    symbol=symbol, sector=sector, side="BUY", setup="ORB_BRK",
                    score=score, price=round_tick(close), sl=sl, tp=tp,
                    vwap=round(vwap, 2), rvol=round(rvol, 2), rsi=round(rsi, 1),
                    atr=round(atr, 2),
                    reason=f"Broke ORB high {orb_high:.2f} above VWAP with RVOL {rvol:.2f}x",
                )
        elif (
            cfg.allow_short
            and close < orb_low
            and prev_c >= orb_low * 0.9985
            and close < vwap
            and ema9 < ema21
        ):
            score = _score(
                base=60.0,
                rvol=rvol,
                trend_aligned=True,
                breadth_aligned=breadth_ratio <= 0.55,
                rsi=rsi,
                side="SELL",
            )
            if score >= cfg.min_signal_score:
                sl = round_tick(close + stop_dist)
                tp = round_tick(close - stop_dist * cfg.rr_target)
                candidate = SignalCandidate(
                    symbol=symbol, sector=sector, side="SELL", setup="ORB_BRK",
                    score=score, price=round_tick(close), sl=sl, tp=tp,
                    vwap=round(vwap, 2), rvol=round(rvol, 2), rsi=round(rsi, 1),
                    atr=round(atr, 2),
                    reason=f"Broke ORB low {orb_low:.2f} below VWAP with RVOL {rvol:.2f}x",
                )

    # 2) VWAP Pullback Reclaim
    if candidate is None and cfg.vwap_pullback_enabled and rvol >= max(1.0, cfg.min_rvol - 0.1):
        near_vwap = abs(float(prev["low"]) - float(prev["vwap"])) / max(vwap, 1.0) < 0.0025
        near_vwap_s = abs(float(prev["high"]) - float(prev["vwap"])) / max(vwap, 1.0) < 0.0025
        if near_vwap and close > vwap and close > prev_c and ema9 > ema21 and 48 <= rsi <= 68:
            score = _score(
                base=56.0,
                rvol=rvol,
                trend_aligned=True,
                breadth_aligned=breadth_ratio >= 0.45,
                rsi=rsi,
                side="BUY",
            )
            if score >= cfg.min_signal_score:
                sl = round_tick(min(float(prev["low"]), close - stop_dist))
                risk = max(close - sl, close * 0.002)
                tp = round_tick(close + risk * cfg.rr_target)
                candidate = SignalCandidate(
                    symbol=symbol, sector=sector, side="BUY", setup="VWAP_PULLBACK",
                    score=score, price=round_tick(close), sl=sl, tp=tp,
                    vwap=round(vwap, 2), rvol=round(rvol, 2), rsi=round(rsi, 1),
                    atr=round(atr, 2),
                    reason=f"VWAP reclaim above {vwap:.2f}, EMA9>EMA21, RSI {rsi:.0f}",
                )
        elif cfg.allow_short and near_vwap_s and close < vwap and close < prev_c and ema9 < ema21 and 32 <= rsi <= 52:
            score = _score(
                base=56.0,
                rvol=rvol,
                trend_aligned=True,
                breadth_aligned=breadth_ratio <= 0.55,
                rsi=rsi,
                side="SELL",
            )
            if score >= cfg.min_signal_score:
                sl = round_tick(max(float(prev["high"]), close + stop_dist))
                risk = max(sl - close, close * 0.002)
                tp = round_tick(close - risk * cfg.rr_target)
                candidate = SignalCandidate(
                    symbol=symbol, sector=sector, side="SELL", setup="VWAP_PULLBACK",
                    score=score, price=round_tick(close), sl=sl, tp=tp,
                    vwap=round(vwap, 2), rvol=round(rvol, 2), rsi=round(rsi, 1),
                    atr=round(atr, 2),
                    reason=f"VWAP rejection below {vwap:.2f}, EMA9<EMA21, RSI {rsi:.0f}",
                )

    # 3) Momentum Continuation
    if candidate is None and cfg.momentum_enabled and rvol >= max(1.25, cfg.min_rvol):
        if ema9 > ema21 and close > vwap and chg_pct >= 0.45 and 56 <= rsi <= 72 and close > float(prev["high"]):
            score = _score(
                base=54.0,
                rvol=rvol,
                trend_aligned=True,
                breadth_aligned=breadth_ratio >= 0.5,
                rsi=rsi,
                side="BUY",
            )
            if score >= cfg.min_signal_score:
                sl = round_tick(close - stop_dist)
                tp = round_tick(close + stop_dist * cfg.rr_target)
                candidate = SignalCandidate(
                    symbol=symbol, sector=sector, side="BUY", setup="MOMENTUM",
                    score=score, price=round_tick(close), sl=sl, tp=tp,
                    vwap=round(vwap, 2), rvol=round(rvol, 2), rsi=round(rsi, 1),
                    atr=round(atr, 2),
                    reason=f"Momentum push +{chg_pct:.2f}% above VWAP, RVOL {rvol:.2f}x",
                )
        elif (
            cfg.allow_short
            and ema9 < ema21
            and close < vwap
            and chg_pct <= -0.45
            and 28 <= rsi <= 44
            and close < float(prev["low"])
        ):
            score = _score(
                base=54.0,
                rvol=rvol,
                trend_aligned=True,
                breadth_aligned=breadth_ratio <= 0.5,
                rsi=rsi,
                side="SELL",
            )
            if score >= cfg.min_signal_score:
                sl = round_tick(close + stop_dist)
                tp = round_tick(close - stop_dist * cfg.rr_target)
                candidate = SignalCandidate(
                    symbol=symbol, sector=sector, side="SELL", setup="MOMENTUM",
                    score=score, price=round_tick(close), sl=sl, tp=tp,
                    vwap=round(vwap, 2), rvol=round(rvol, 2), rsi=round(rsi, 1),
                    atr=round(atr, 2),
                    reason=f"Downside momentum {chg_pct:.2f}% below VWAP, RVOL {rvol:.2f}x",
                )

    if candidate is not None and cfg.market_direction_gate:
        if candidate.side == "BUY" and breadth_ratio < cfg.breadth_long_min:
            candidate = None
        elif candidate.side == "SELL" and breadth_ratio > cfg.breadth_short_max:
            candidate = None

    if candidate is not None and cfg.htf_stock_trend and stock_daily_trend != 0:
        if candidate.side == "BUY" and stock_daily_trend != 1:
            candidate = None
        elif candidate.side == "SELL" and stock_daily_trend != -1:
            candidate = None

    if candidate is not None and cfg.htf_nifty_trend and nifty_daily_trend != 0:
        if candidate.side == "BUY" and nifty_daily_trend != 1:
            candidate = None
        elif candidate.side == "SELL" and nifty_daily_trend != -1:
            candidate = None

    return metrics, candidate


def _score(
    base: float,
    rvol: float,
    trend_aligned: bool,
    breadth_aligned: bool,
    rsi: float,
    side: str,
) -> float:
    s = base
    s += min(16.0, max(0.0, (rvol - 1.0) * 14.0))
    if trend_aligned:
        s += 6.0
    if breadth_aligned:
        s += 7.0
    if side == "BUY" and 54 <= rsi <= 68:
        s += 6.0
    elif side == "SELL" and 32 <= rsi <= 46:
        s += 6.0
    return round(min(98.0, max(0.0, s)), 1)
