"""Swing playbook distilled from 'Swing Trading For Dummies' (Bassal): market direction -> trend/range mode -> entry
-> stop/target -> dynamic exit -> risk-based size.  Pure functions on daily OHLCV; everything at row t uses data
known at the close of t.  Long-only (CNC): a bearish market means cash, not shorts.

These are RULES FROM A BOOK, not validated edge: they only drive live decisions after passing research.tournament."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    c, h, l, v = f["close"], f["high"], f["low"], f["volume"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = _wilder(tr, 14)
    f["pdi"] = 100 * _wilder(pd.Series(pdm, index=f.index), 14) / atr
    f["mdi"] = 100 * _wilder(pd.Series(mdm, index=f.index), 14) / atr
    dx = 100 * (f["pdi"] - f["mdi"]).abs() / (f["pdi"] + f["mdi"]).replace(0, np.nan)
    f["adx"] = _wilder(dx.fillna(0), 14)
    f["adx_slope"] = f["adx"].diff(3)
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    f["stoch_k"] = k.rolling(3).mean()
    f["stoch_d"] = f["stoch_k"].rolling(3).mean()
    f["macd"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_sig"] = f["macd"].ewm(span=9, adjust=False).mean()
    f["sma9"], f["sma17"], f["sma45"], f["sma50"] = (c.rolling(n).mean() for n in (9, 17, 45, 50))
    f["sma200"] = c.rolling(200).mean()
    f["atr14"] = atr
    f["hh26"] = h.rolling(26).max().shift(1)                 # prior 26-day high (excludes today)
    f["hh252"] = h.rolling(252, min_periods=120).max().shift(1)
    f["ll20"] = l.rolling(20).min().shift(1)
    f["vol50"] = v.rolling(50).mean().shift(1)
    f["vol_x"] = v / f["vol50"]
    f["turnover20"] = (c * v).rolling(20).mean()
    d = c.diff()
    up_ = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn_ = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = (100 - 100 / (1 + up_ / dn_.replace(0, np.nan))).fillna(50)
    # "day of strength": 3 consecutive lower highs, then today's high clears the prior day's high
    lh = (h.shift(1) < h.shift(2)) & (h.shift(2) < h.shift(3)) & (h.shift(3) < h.shift(4))
    f["day_of_strength"] = (lh & (h > h.shift(1)) & (c > c.shift(1))).fillna(False)
    # a fresh 26-day high = first one in the last ~30 days (book: avoid late, repeated breakouts)
    new_hi = (c > f["hh26"]).fillna(False)
    f["fresh_hi26"] = new_hi & (new_hi.shift(1).rolling(30, min_periods=1).sum() == 0)
    f["first_52w"] = ((c > f["hh252"]) & ((c.shift(1) <= f["hh252"].shift(1)).rolling(1).max() > 0)).fillna(False)
    # Range-trading helpers: support/resistance = 40-day low/high channel
    f["sup40"] = l.rolling(40).min().shift(1)
    f["res40"] = h.rolling(40).max().shift(1)
    f["range_width"] = (f["res40"] - f["sup40"]) / c
    return f


def market_score(bench: pd.DataFrame) -> pd.DataFrame:
    """Index direction per the book: 9-week (~45d) MA slope, 17-day MA slope, MACD vs signal. score 0..3."""
    b = add_indicators(bench)
    out = pd.DataFrame(index=b.index)
    out["wk_up"] = b["sma45"] > b["sma45"].shift(5)
    out["d17_up"] = (b["close"] > b["sma17"]) & (b["sma17"] > b["sma17"].shift(3))
    out["macd_up"] = b["macd"] > b["macd_sig"]
    out["score"] = out[["wk_up", "d17_up", "macd_up"]].sum(axis=1).astype(int)
    out["adx"] = b["adx"]
    out["stance"] = np.where(out["score"] >= 3, "NET_LONG", np.where(out["score"] == 2, "NEUTRAL", "CASH"))
    return out


def mode_series(f: pd.DataFrame) -> pd.Series:
    """TREND if ADX>=30, RANGE if ADX<=20, else follow ADX slope (rising -> TREND, falling -> RANGE)."""
    adx = f["adx"]
    m = np.where(adx >= 30, "TREND", np.where(adx <= 20, "RANGE", np.where(f["adx_slope"] > 0, "TREND", "RANGE")))
    return pd.Series(m, index=f.index)


def stage_series(f: pd.DataFrame) -> pd.Series:
    """Security life cycle: expansion (up-trend) / distribution (topping) / contraction (down) / accumulation (basing)."""
    c = f["close"]
    up = (c > f["sma50"]) & (f["sma50"] > f["sma200"])
    down = (c < f["sma50"]) & (f["sma50"] < f["sma200"])
    topping = (c < f["sma50"]) & (f["sma50"] >= f["sma200"])
    return pd.Series(np.select([up, down, topping], ["EXPANSION", "CONTRACTION", "DISTRIBUTION"], "ACCUMULATION"), index=f.index)


def trend_entry(f: pd.DataFrame, vol_mult: float = 1.5, adx_min: float = 20) -> pd.Series:
    """Book trend entry: fresh 26-day high (or first 52-week high), ADX>min with +DI>-DI, volume >= 1.5x 50d avg,
    in expansion stage and not over-extended (<2 ATR above the broken level)."""
    brk = (f["fresh_hi26"] | f["first_52w"]) & ((f["close"] - f["hh26"]) <= 2 * f["atr14"])
    e = brk & (f["adx"] > adx_min) & (f["pdi"] > f["mdi"]) & (f["vol_x"] >= vol_mult) & (stage_series(f) == "EXPANSION")
    return e.fillna(False)


def day_of_strength_entry(f: pd.DataFrame) -> pd.Series:
    e = f["day_of_strength"] & (f["adx"] > 20) & (f["pdi"] > f["mdi"]) & (stage_series(f) == "EXPANSION") & (f["vol_x"] >= 1.0)
    return e.fillna(False)


def range_entry(f: pd.DataFrame, lo: float = 20, min_width: float = 0.08) -> pd.Series:
    """Book range entry: ADX<=25 sideways market, price within 1 ATR of support, stochastic %K crosses up through %D
    from below `lo` (oversold) with RSI(14) < 45; channel wide enough that target (resistance) beats costs."""
    near_sup = (f["low"] <= f["sup40"] + f["atr14"])
    cross = (f["stoch_k"] > f["stoch_d"]) & (f["stoch_k"].shift(1) <= f["stoch_d"].shift(1)) & (f["stoch_k"].shift(1) < lo + 10)
    e = near_sup & cross & (f["rsi14"] < 45) & (f["adx"] <= 25) & (f["range_width"] >= min_width) & (f["close"] > f["sup40"])
    return e.fillna(False)


def bullish_divergence(f: pd.DataFrame, look: int = 20) -> pd.Series:
    """Price makes a lower low vs `look` days ago while RSI makes a higher low (book: strongest reversal signal)."""
    pl = f["low"] < f["low"].shift(look).rolling(5).min()
    rl = f["rsi14"] > f["rsi14"].shift(look).rolling(5).min()
    return (pl & rl & (f["rsi14"] < 40)).fillna(False)


def liquid(f: pd.DataFrame, min_turnover: float = 5e7) -> pd.Series:
    return (f["turnover20"] >= min_turnover).fillna(False)


def round_number_safe_stop(stop: float) -> float:
    """Book: stops on round numbers get hunted; nudge just below a round level."""
    step = 100 if stop >= 1000 else 10 if stop >= 100 else 1
    r = round(stop / step) * step
    return round(r - 0.05 * (1 if stop >= 100 else 0.2), 2) if abs(stop - r) < 0.003 * stop else round(stop, 2)


def position_size(capital: float, entry: float, stop: float, risk_pct: float = 0.75, max_pos_pct: float = 6.0,
                  open_risk_pct: float = 0.0, max_open_risk_pct: float = 7.0, adv_shares: float | None = None) -> dict:
    """shares = risk$/(entry-stop); capped by position ceiling, total open-risk budget and 5% of ADV."""
    per = entry - stop
    if per <= 0 or entry <= 0:
        return {"shares": 0, "why": "stop is not below entry"}
    budget = min(risk_pct, max(0.0, max_open_risk_pct - open_risk_pct))
    sh = int(capital * budget / 100 / per)
    caps = {"risk": sh, "position_cap": int(capital * (max_pos_pct / 100) / entry)}
    if adv_shares:
        caps["adv_5pct"] = int(0.05 * adv_shares)
    why = min(caps, key=caps.get)
    sh = max(0, min(caps.values()))
    return {"shares": sh, "limited_by": why, "risk_inr": round(sh * per, 2), "risk_pct": round(sh * per / capital * 100, 3)}


def exit_advice(f: pd.DataFrame, entry_price: float, entry_idx: int | None, stop: float, mode: str = "TREND",
                target: float | None = None, max_hold: int = 10) -> dict:
    """Dynamic exit read for an open long on the latest bar. Returns action HOLD / TIGHTEN / EXIT / TAKE_PARTIAL."""
    x = f.iloc[-1]
    c = float(x["close"])
    reasons, action = [], "HOLD"
    new_stop = stop
    r_mult = (c - entry_price) / max(entry_price - stop, 1e-9)
    if c <= stop:
        return {"action": "EXIT", "reasons": ["stop hit"], "stop": stop, "r": round(r_mult, 2)}
    if mode == "TREND":
        if c < x["sma9"]:
            action, _ = "EXIT", reasons.append("closed below 9-day average (trend weakening)")
        if x["mdi"] > x["pdi"] and f["mdi"].iloc[-2] <= f["pdi"].iloc[-2]:
            action, _ = "EXIT", reasons.append("-DI crossed above +DI (trend turned down)")
        if x["adx"] < f["adx"].iloc[-4:].max() - 5 and x["adx"] > 25 and action == "HOLD":
            action, _ = "TIGHTEN", reasons.append("ADX rolling over from its peak")
    else:
        if x["stoch_k"] > 80 and x["stoch_k"] < x["stoch_d"]:
            action, _ = "EXIT", reasons.append("stochastic turned down from overbought (range top)")
        elif target and c >= 0.97 * target:
            action, _ = "TAKE_PARTIAL", reasons.append("near other side of the range")
    if r_mult >= 1.0 and action == "HOLD":
        action, _ = "TAKE_PARTIAL", reasons.append("up 1R: bank half, trail the rest")
    if r_mult >= 1.0:
        new_stop = max(new_stop, entry_price)                    # break-even once 1R
    if r_mult >= 2.0:
        new_stop = max(new_stop, float(x["sma9"]))
    if entry_idx is not None and len(f) - 1 - entry_idx >= max_hold and action == "HOLD":
        action, _ = "EXIT", reasons.append(f"time stop: {max_hold} days held")
    return {"action": action, "reasons": reasons or ["trend intact"], "stop": round(float(new_stop), 2), "r": round(r_mult, 2)}


def playbook(f: pd.DataFrame, market: dict | None = None) -> dict:
    """Decision for the LAST bar of an indicator frame (f = add_indicators(df))."""
    mode = str(mode_series(f).iloc[-1])
    stage = str(stage_series(f).iloc[-1])
    sig = []
    if trend_entry(f).iloc[-1]:
        sig.append("TREND_BREAKOUT")
    if day_of_strength_entry(f).iloc[-1]:
        sig.append("DAY_OF_STRENGTH")
    if range_entry(f).iloc[-1]:
        sig.append("RANGE_BOUNCE")
    if bullish_divergence(f).iloc[-1]:
        sig.append("BULLISH_DIVERGENCE")
    x = f.iloc[-1]
    stance = (market or {}).get("stance", "NET_LONG")
    allowed = stance == "NET_LONG" or (stance == "NEUTRAL" and mode == "RANGE")
    fit = [s for s in sig if (mode == "TREND" and s in ("TREND_BREAKOUT", "DAY_OF_STRENGTH")) or (mode == "RANGE" and s in ("RANGE_BOUNCE", "BULLISH_DIVERGENCE"))]
    stop = float(x["low"] - 0.25 * x["atr14"]) if mode == "TREND" else float(x["sup40"] - 0.25 * x["atr14"])
    target = float(x["res40"]) if mode == "RANGE" else None
    return {"mode": mode, "stage": stage, "adx": round(float(x["adx"]), 1), "signals": sig, "matching": fit,
            "market_stance": stance, "allowed": bool(allowed and fit), "stop": round_number_safe_stop(stop) if np.isfinite(stop) else None,
            "target": round(target, 2) if target and np.isfinite(target) else None,
            "exit_rules": ["close below 9-day average" if mode == "TREND" else "stochastic down from >80 or range top",
                           "-DI crosses +DI" if mode == "TREND" else "close below support",
                           "10-day time stop", "break-even after 1R, bank half"]}
