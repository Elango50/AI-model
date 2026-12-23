"""Swing (daily, long-only CNC) strategy library.

Every signal is computed from data available at the CLOSE of day t; the backtester enters at the OPEN of t+1.
Each strategy exposes a small parameter grid (kept deliberately tiny to limit multiple-testing).
"""
from __future__ import annotations

import itertools
import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

MIN_TURNOVER_INR = 5e7  # 20d average traded value filter (liquidity)


def _rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def market_context(data: dict[str, pd.DataFrame], bench_name: str = "NIFTY50") -> pd.DataFrame:
    """Market-direction flags on the NIFTY calendar. Everything is known by the NEXT Indian open:
    the US close of date t happens (~02:00 IST) before the t+1 open where entries are filled."""
    nb = data[bench_name]["close"]
    ctx = pd.DataFrame(index=nb.index)
    ctx["nifty_up"] = ((nb > nb.rolling(50).mean()) & (nb.rolling(20).mean() > nb.rolling(20).mean().shift(5))).fillna(False)
    ctx["nifty_strong"] = (ctx["nifty_up"] & (nb > nb.rolling(200).mean())).fillna(False)
    if "SPX" in data:
        sp = data["SPX"]["close"].reindex(nb.index).ffill()
        ctx["spx_ok"] = ((sp > sp.rolling(50).mean()) & (sp.pct_change() > -0.01)).fillna(False)
    else:
        ctx["spx_ok"] = True
    if "INDIAVIX" in data:
        v = data["INDIAVIX"]["close"].reindex(nb.index).ffill()
        ctx["vix_ok"] = ((v <= 22) & (v <= 1.15 * v.rolling(10).mean())).fillna(False)
    else:
        ctx["vix_ok"] = True
    ctx["mkt_full"] = ctx["nifty_up"] & ctx["spx_ok"] & ctx["vix_ok"]
    ctx["nifty_ret20"] = nb.pct_change(20)
    ctx["nifty_dist50"] = nb / nb.rolling(50).mean() - 1
    if "SPX" in data:
        ctx["spx_ret5"] = data["SPX"]["close"].reindex(nb.index).ffill().pct_change(5)
    if "INDIAVIX" in data:
        vv = data["INDIAVIX"]["close"].reindex(nb.index).ffill()
        ctx["vix_level"], ctx["vix_chg5"] = vv, vv.pct_change(5)
    return ctx


def prepare(df: pd.DataFrame, bench_close: pd.Series | None, ctx: pd.DataFrame | None = None) -> pd.DataFrame:
    f = df.copy()
    c = f["close"]
    for n in (5, 20, 50, 100, 200):
        f[f"sma{n}"] = c.rolling(n).mean()
    f["ema20"] = c.ewm(span=20, adjust=False).mean()
    f["atr14"] = _atr(f, 14)
    f["atr50"] = _atr(f, 50)
    f["rsi2"] = _rsi(c, 2)
    f["rsi14"] = _rsi(c, 14)
    for n in (10, 20, 55):
        f[f"hh{n}"] = f["high"].rolling(n).max().shift(1)  # prior N-day high, excludes today
    f["ret5"] = c.pct_change(5)
    f["ret60"] = c.pct_change(60)
    f["turnover20"] = (c * f["volume"]).rolling(20).mean()
    f["liquid"] = f["turnover20"] >= MIN_TURNOVER_INR
    if bench_close is not None:
        b = bench_close.reindex(f.index).ffill()
        f["rs60"] = f["ret60"] - b.pct_change(60)
        f["bench_up"] = b > b.rolling(200).mean()
    else:
        f["rs60"] = np.nan
        f["bench_up"] = True
    rng = (f["high"] - f["low"]).replace(0, np.nan)
    f["close_loc"] = (c - f["low"]) / rng                      # 1.0 = closed on the high
    f["body_frac"] = (c - f["open"]) / rng                     # >0.5 = strong bullish body
    f["vol_ratio"] = f["volume"] / f["volume"].rolling(20).mean().shift(1)
    f["touches"] = (f["high"] >= 0.985 * f["hh20"]).astype(float).rolling(20).sum().shift(1)  # tests of resistance
    if ctx is not None:
        for col in ctx.columns:
            f[col] = ctx[col].reindex(f.index).ffill().fillna(False)
    else:
        for col in ("nifty_up", "nifty_strong", "spx_ok", "vix_ok", "mkt_full"):
            f[col] = True
    return f


@dataclass(frozen=True)
class Strategy:
    name: str
    horizon: str
    grid: list[dict]
    build: Callable[[pd.DataFrame, dict, str], tuple[np.ndarray, np.ndarray | None]]
    description: str


def _arr(s: pd.Series) -> np.ndarray:
    return s.fillna(False).to_numpy(dtype=bool)


def _donchian(f, p, _sym):
    hh = f[f"hh{p['n']}"]
    e = (f["close"] > hh) & (f["close"] > f["sma200"]) & (f["close"] > f["sma50"]) & f["liquid"]
    return _arr(e), None


def _rsi2(f, p, _sym):
    e = (f["close"] > f["sma200"]) & (f["rsi2"] < p["rsi_th"]) & (f["close"] < f["sma5"]) & f["liquid"]
    x = f["close"] > f["sma5"]
    return _arr(e), _arr(x)


def _relstr(f, p, _sym):
    e = (f["rs60"] > p["rs_min"]) & (f["close"] > f["hh20"]) & (f["close"] > f["sma100"]) & f["liquid"] & f["bench_up"].astype(bool)
    return _arr(e), None


def _volcon(f, p, _sym):
    squeeze = (f["atr14"] / f["atr50"]).shift(1) < 0.8
    e = squeeze & (f["close"] > f["hh10"]) & (f["close"] > f["sma50"]) & (f["close"] > f["sma200"]) & f["liquid"]
    return _arr(e), None


def _pullback(f, p, _sym):
    e = (
        (f["close"] > f["sma100"]) & (f["sma50"] > f["sma100"]) & (f["low"] <= f["ema20"])
        & (f["close"] > f["ema20"]) & (f["ret5"] < 0) & f["rsi14"].between(35, 55) & f["liquid"]
    )
    return _arr(e), None


def _placebo(f, p, sym):
    rng = np.random.default_rng(zlib.crc32(sym.encode()) ^ 12345)
    e = (rng.random(len(f)) < p["prob"]) & f["liquid"].to_numpy(dtype=bool)
    return e, None


def _pa_breakout(f, p, _sym):
    """Price-action breakout with false-breakout defences, traded only WITH the market.

    Quality filters (all at the signal close): decisive close beyond resistance (>= 0.25 ATR), strong close location
    and body, volume expansion, resistance tested >= 2 times, not extended (anti-chase), stock uptrend + relative
    strength, market gate. `retest` mode instead waits up to 4 days for a pullback to the broken level that holds."""
    atr = f["atr14"]
    lvl = f["hh20"]
    base = (
        (f["close"] > lvl + 0.25 * atr) & (f["close_loc"] >= 0.70) & (f["body_frac"] >= 0.50)
        & (f["vol_ratio"] >= p["vol_mult"]) & (f["touches"] >= 2) & ((f["close"] - lvl) <= 1.5 * atr)
        & (f["close"] > f["sma50"]) & (f["sma50"] > f["sma200"]) & (f["rs60"] > 0) & f["liquid"]
    )
    gate = f["nifty_up"] if p["gate"] == "nifty" else f["mkt_full"]
    gate = gate.astype(bool)
    if p["mode"] == "confirm":
        return _arr(base & gate), None, lvl.to_numpy(float)
    n = len(f)
    c, o, lo = f["close"].to_numpy(float), f["open"].to_numpy(float), f["low"].to_numpy(float)
    a, b, g, lv = atr.to_numpy(float), base.to_numpy(bool), gate.to_numpy(bool), lvl.to_numpy(float)
    entry = np.zeros(n, bool)
    level = np.full(n, np.nan)
    active_lvl, age = np.nan, 99
    for k in range(n):
        if b[k]:
            active_lvl, age = lv[k], 0
            continue
        if np.isfinite(active_lvl):
            age += 1
            if c[k] < active_lvl or age > 4:       # breakout failed or went stale
                active_lvl, age = np.nan, 99
            elif lo[k] <= active_lvl + 0.3 * a[k] and c[k] > active_lvl and c[k] > o[k] and g[k]:
                entry[k], level[k] = True, active_lvl
                active_lvl, age = np.nan, 99
    return entry, None, level


def _book_frame(f):
    from signals import book_rules as br
    b = br.add_indicators(f[["open", "high", "low", "close", "volume"]])
    b["mode"] = br.mode_series(b)
    b["liq"] = br.liquid(b)
    return b


def _book_trend(f, p, _sym):
    from signals import book_rules as br
    b = _book_frame(f)
    e = br.trend_entry(b, p["vol_mult"]) & (b["mode"] == "TREND") & b["liq"] & f["nifty_up"].astype(bool)
    return _arr(e), None


def _book_range(f, p, _sym):
    from signals import book_rules as br
    b = _book_frame(f)
    e = br.range_entry(b) & (b["mode"] == "RANGE") & b["liq"] & f["nifty_up"].astype(bool) & (b["close"] > b["sma200"])
    return _arr(e), None


def _book_dynamic(f, p, _sym):
    """Both playbooks, chosen per bar by ADX mode, only when the index is net-long (book's market-direction rule)."""
    t, _ = _book_trend(f, {"vol_mult": 1.5}, _sym)
    r, _ = _book_range(f, p, _sym)
    return t | r, None


def _lib_common(f):
    c = f["close"]
    v = f["volume"]
    return c, v, v.rolling(50).mean().shift(1)


def _vcp(f, p, _s):
    c, v, v50 = _lib_common(f)
    h = f["high"]
    rng = lambda a, b: (h.rolling(a).max() / f["low"].rolling(a).min() - 1)
    contract = (rng(10, 0) < rng(30, 0) * 0.6) & (rng(30, 0) < 0.35)
    stack = (c > f["sma50"]) & (f["sma50"] > f["sma100"]) & (f["sma100"] > f["sma200"])
    near = c > 0.75 * h.rolling(252, min_periods=120).max()
    dry = v.rolling(5).mean().shift(1) < v50
    brk = (c > f["hh10"]) & (v >= 1.4 * v50) & (c.pct_change(60).shift(10) > 0.25)
    e = contract & stack & near & dry & brk & (f["rs60"] > 0) & f["bench_up"].astype(bool) & f["liquid"]
    return _arr(e), None


def _prox_pullback(f, p, _s):
    c = f["close"]
    hi = f["high"].rolling(252, min_periods=120).max()
    e = (c >= 0.95 * hi.shift(1)) & (f["low"] <= f["ema20"]) & (c > f["ema20"]) & (f["ret5"] < 0) & (c > f["sma50"]) & (f["sma50"] > f["sma200"]) & f["liquid"]
    return _arr(e), None


def _ma_stack(f, p, _s):
    c = f["close"]
    e10, e21 = c.ewm(span=10, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    st = (e10 > e21) & (e21 > f["sma50"]) & (f["sma50"] > f["sma200"])
    e = st & ~st.shift(1, fill_value=False) & f["liquid"] & f["bench_up"].astype(bool)
    return _arr(e), None


def _adx_trend(f, p, _s):
    from signals import book_rules as br
    b = br.add_indicators(f[["open", "high", "low", "close", "volume"]])
    e = (b["adx"] > 25) & (b["adx_slope"] > 0) & (b["pdi"] > b["mdi"]) & (b["close"] > b["sma50"]) & (b["pdi"].shift(1) <= b["mdi"].shift(1)) & f["liquid"]
    return _arr(e), None


def _multi_period(f, p, _s):
    c = f["close"]
    pos = (c.pct_change(63) > 0) & (c.pct_change(126) > 0) & (c.pct_change(252) > 0)
    e = pos & (f["rs60"] > p["rs"]) & (c > f["hh20"]) & (c > f["sma50"]) & f["liquid"]
    return _arr(e), None


def _frog(f, p, _s):
    c = f["close"]
    r = c.pct_change()
    smooth = (r > 0).rolling(126).mean() - (r < 0).rolling(126).mean()          # information discreteness proxy
    e = (c.pct_change(126) > 0.15) & (smooth > 0.08) & (c > f["hh20"]) & (c > f["sma50"]) & f["liquid"]
    return _arr(e), None


def _vw_trend(f, p, _s):
    c, v = f["close"], f["volume"]
    vwap21 = (c * v).rolling(21).sum() / v.rolling(21).sum()
    e = (c > vwap21) & (c.shift(1) <= vwap21.shift(1)) & (c > f["sma50"]) & (f["sma50"] > f["sma200"]) & f["liquid"]
    return _arr(e), None


def _roc_breakout(f, p, _s):
    c = f["close"]
    roc = c.pct_change(20)
    e = (roc > 0.10) & (roc.shift(1) <= 0.10) & (c > f["hh20"]) & (c > f["sma50"]) & f["liquid"]
    return _arr(e), None


def _trend_template(f, p, _s):
    c = f["close"]
    hi, lo = f["high"].rolling(252, min_periods=120).max(), f["low"].rolling(252, min_periods=120).min()
    tt = ((c > f["sma50"]) & (f["sma50"] > f["sma100"]) & (f["sma100"] > f["sma200"]) & (f["sma200"] > f["sma200"].shift(21))
          & (c >= 1.3 * lo) & (c >= 0.75 * hi) & (f["rs60"] > 0))
    e = tt & ~tt.shift(1, fill_value=False) & f["liquid"]
    return _arr(e), None


def _qulla(f, p, _s):
    c = f["close"]
    prior = c.pct_change(40).shift(10) > 0.30
    tight = (f["high"].rolling(8).max() / f["low"].rolling(8).min() - 1) < 0.10
    e = prior & tight.shift(1, fill_value=False) & (c > f["hh10"]) & (f["vol_ratio"] >= 1.5) & (c > f["sma50"]) & f["liquid"]
    return _arr(e), None


def _grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*axes.values())]


STRATEGIES: list[Strategy] = [
    Strategy("pa_breakout", "swing",
             _grid(mode=["confirm", "retest"], gate=["nifty", "full"], vol_mult=[1.5], stop_atr=[2.0], rr=[2.0],
                   maxhold=[10], buf_atr=[0.5], max_risk_atr=[2.5]),
             _pa_breakout,
             "Price-action breakout: decisive close over tested resistance, volume + strong bar, anti-chase, market gate; "
             "static structure stop + 2R target (no post-entry management); false breakouts are screened out BEFORE entry"),
    Strategy("donchian_trend", "swing", _grid(n=[20, 55], stop_atr=[1.5, 2.5], rr=[2.0, 3.0], maxhold=[10]), _donchian,
             "Close above prior N-day high, in an SMA50/SMA200 uptrend; ATR stop, R-multiple target, 10d time stop"),
    Strategy("rsi2_meanrev", "swing", _grid(rsi_th=[5, 10], stop_atr=[2.0, 3.0], rr=[None], maxhold=[5]), _rsi2,
             "RSI(2) oversold below SMA5 inside an SMA200 uptrend; exit on close above SMA5 or 5d time stop"),
    Strategy("relstrength_breakout", "swing", _grid(rs_min=[0.05, 0.10], stop_atr=[2.0, 3.0], rr=[2.0, 3.0], maxhold=[10]), _relstr,
             "60d outperformance vs NIFTY plus 20d-high breakout while NIFTY above its SMA200"),
    Strategy("vol_contraction", "swing", _grid(stop_atr=[1.5, 2.5], rr=[2.0, 3.0], maxhold=[10]), _volcon,
             "ATR(14)/ATR(50) < 0.8 squeeze then 10d-high breakout in an uptrend"),
    Strategy("trend_pullback", "swing", _grid(stop_atr=[2.0, 3.0], rr=[2.0, 3.0], maxhold=[10]), _pullback,
             "Uptrend (SMA50>SMA100) pullback to EMA20 that closes back above it, RSI14 35-55"),
    Strategy("book_trend", "swing", _grid(vol_mult=[1.5], stop_atr=[1.5, 2.5], rr=[2.0, 3.0], maxhold=[10]), _book_trend,
             "Book trend entry: fresh 26d/52w high, ADX>20 +DI>-DI, volume>=1.5x50d, expansion stage, NIFTY up"),
    Strategy("book_range", "swing", _grid(stop_atr=[1.5, 2.5], rr=[1.5, 2.0], maxhold=[10]), _book_range,
             "Book range entry: ADX<=20-25 sideways, at 40d support, stochastic cross-up from oversold, RSI<45"),
    Strategy("book_dynamic", "swing", _grid(stop_atr=[2.0], rr=[2.0], maxhold=[10]), _book_dynamic,
             "Book playbook switching trend/range by ADX, only when NIFTY net-long"),
    Strategy("lib_vcp", "swing", _grid(stop_atr=[1.5, 2.5], rr=[2.0, 4.0], maxhold=[15]), _vcp, "Minervini VCP: contracting ranges, volume dry-up, pivot breakout on volume"),
    Strategy("lib_prox_pullback", "swing", _grid(stop_atr=[2.0], rr=[2.0, 3.0], maxhold=[10]), _prox_pullback, "Pullback to EMA20 while within 5% of 52w high"),
    Strategy("lib_ma_stack", "swing", _grid(stop_atr=[2.0, 3.0], rr=[3.0], maxhold=[15]), _ma_stack, "EMA10>EMA21>SMA50>SMA200 fresh alignment"),
    Strategy("lib_adx_trend", "swing", _grid(stop_atr=[2.0, 3.0], rr=[3.0], maxhold=[15]), _adx_trend, "ADX>25 rising with fresh +DI/-DI cross"),
    Strategy("lib_multi_period", "swing", _grid(rs=[0.0, 0.05], stop_atr=[2.5], rr=[3.0], maxhold=[15]), _multi_period, "3/6/12m returns all positive + 20d breakout"),
    Strategy("lib_frog", "swing", _grid(stop_atr=[2.5], rr=[3.0], maxhold=[15]), _frog, "Smooth (frog-in-the-pan) momentum + breakout"),
    Strategy("lib_vw_trend", "swing", _grid(stop_atr=[2.0], rr=[2.0, 3.0], maxhold=[10]), _vw_trend, "Close crosses above 21d VWAP in uptrend"),
    Strategy("lib_roc_breakout", "swing", _grid(stop_atr=[2.0, 3.0], rr=[3.0], maxhold=[10]), _roc_breakout, "20d ROC crosses 10% with 20d breakout"),
    Strategy("lib_trend_template", "swing", _grid(stop_atr=[2.5], rr=[3.0], maxhold=[15]), _trend_template, "Minervini trend template, first day passing"),
    Strategy("lib_qullamaggie", "swing", _grid(stop_atr=[1.5, 2.5], rr=[3.0], maxhold=[10]), _qulla, "Prior 30% leg, tight base, breakout on volume"),
    Strategy("placebo_random", "swing", _grid(prob=[0.02], stop_atr=[2.0], rr=[2.0], maxhold=[10]), _placebo,
             "Random entries (validator sanity check: this MUST be rejected)"),
]


def cfg_id(strategy: str, params: dict) -> str:
    return strategy + "|" + ",".join(f"{k}={v}" for k, v in params.items())
