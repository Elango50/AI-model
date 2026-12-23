"""Pre-registered test: equal-weight point-in-time Nifty 100 basket, with/without trend filter and vol targeting.

Variants fixed before running (8, all reported; counted as trials):
  EW basket | +trend filter (NIFTY > 200DMA else cash) | +vol target (12%) | +both ; same four on the NIFTY index itself.
Costs: 0.20% one-way on turnover for the basket, 0.05% one-way for the index (ETF-like). Cash earns 0 (conservative).
Placebo: the trend filter's on/off series shuffled in 21-day blocks (same duty cycle) - does timing matter at all?"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import trials
from .backtest import equity_stats
from .pit import load_close

ROOT = Path(__file__).resolve().parents[1]
HOLD = pd.Timestamp("2023-01-01")
START = pd.Timestamp("2017-06-01")
TARGET_VOL = 0.12


def basket_returns(close: pd.DataFrame, mem: pd.DataFrame, cost1: float) -> pd.Series:
    ret = close.pct_change().fillna(0.0)
    rb = close.groupby([close.index.year, close.index.month]).tail(1).index
    w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    prev = pd.Series(0.0, index=close.columns)
    turn = pd.Series(0.0, index=close.index)
    for d in rb:
        i = close.index.get_loc(d)
        if i + 1 >= len(close):
            continue
        el = close.columns[mem.loc[d] & close.loc[d].notna()]
        new = pd.Series(0.0, index=close.columns)
        if len(el):
            new[el] = 1.0 / len(el)
        turn.iloc[i + 1] = (new - prev).abs().sum()
        prev = new
        w.iloc[i + 1:] = new.values
    w = w.shift(1).fillna(0.0)
    return (w * ret).sum(axis=1) - turn * cost1


def apply(base: pd.Series, bench: pd.Series, trend: bool, vol: bool, cost1: float, on: pd.Series | None = None) -> pd.Series:
    expo = pd.Series(1.0, index=base.index)
    if trend:
        sig = on if on is not None else (bench > bench.rolling(200).mean()).astype(float)
        expo = expo * sig.shift(1).fillna(0.0)
    if vol:
        rv = base.rolling(20).std() * np.sqrt(252)
        expo = expo * (TARGET_VOL / rv).clip(upper=1.0).shift(1).fillna(0.0)
    return base * expo - expo.diff().abs().fillna(0.0) * cost1


def stats(r: pd.Series) -> dict:
    s = equity_stats(r)
    return {k: round(float(s[k]), 4) for k in ("cagr", "sharpe", "max_dd", "total_ret")}


def main() -> dict:
    close, bench, mem = load_close()
    bench = bench.reindex(close.index).ffill()
    bk = basket_returns(close, mem, 0.002)
    bk_gross = basket_returns(close, mem, 0.0)
    idx = bench.pct_change().fillna(0.0)
    res, series = {}, {}
    for nm, base, c in (("basket", bk, 0.002), ("index", idx, 0.0005)):
        for tr, vo in ((False, False), (True, False), (False, True), (True, True)):
            r = apply(base, bench, tr, vo, c)
            r = r[r.index >= START]
            key = f"{nm}{'+trend' if tr else ''}{'+vol' if vo else ''}"
            series[key] = r
            res[key] = {"all": stats(r), "holdout_2023+": stats(r[r.index >= HOLD]), "pre_2023": stats(r[r.index < HOLD])}
    # placebo for the trend filter on the basket (block-shuffled timing, same duty cycle)
    on = (bench > bench.rolling(200).mean()).astype(float)
    duty = float(on[on.index >= START].mean())
    rng = np.random.default_rng(0)
    blocks = [on.iloc[i:i + 21].values for i in range(0, len(on), 21)]
    sh, dd, cg = [], [], []
    for _ in range(200):
        order = rng.permutation(len(blocks))
        v = np.concatenate([blocks[j] for j in order])[: len(on)]
        r = apply(bk, bench, True, False, 0.002, on=pd.Series(v, index=on.index))
        s = equity_stats(r[r.index >= START])
        sh.append(s["sharpe"]); dd.append(s["max_dd"]); cg.append(s["cagr"])
    real = res["basket+trend"]["all"]
    res["placebo_trend_timing_basket"] = {
        "duty_cycle": round(duty, 3), "real_sharpe": real["sharpe"], "placebo_sharpe_mean": round(float(np.mean(sh)), 3),
        "placebo_sharpe_p95": round(float(np.quantile(sh, .95)), 3), "real_maxdd": real["max_dd"],
        "placebo_maxdd_mean": round(float(np.mean(dd)), 3), "placebo_maxdd_p5": round(float(np.quantile(dd, .05)), 3),
        "placebo_cagr_mean": round(float(np.mean(cg)), 3)}
    res["basket_gross_of_costs"] = stats(bk_gross[bk_gross.index >= START])
    res["meta"] = {"start": str(START.date()), "holdout": str(HOLD.date()), "target_vol": TARGET_VOL,
                   "cost_one_way": {"basket": 0.002, "index": 0.0005}, "cash_return": 0.0,
                   "caveat": "delisted/merged former members lack prices -> basket still flattered; trend/vol rules fixed before running"}
    trials.register("basket_filter", 8)
    (ROOT / "models" / "basket_filter_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
