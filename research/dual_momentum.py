"""Pre-registered dual-momentum test on Nifty-100 (rules fixed before running, no grid).

Relative momentum: rank by 12-1 month return, hold top K equal-weight.  Absolute momentum: invest only when NIFTY's
12-month return beats the cash hurdle, else cash (0% return, conservative).  Monthly rebalance; signal at the month's
last close, traded one session later (no look-ahead); cost = turnover x half of the CNC round-trip cost."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import equity_stats
from .costs import CostModel
from .data import BENCH_NAME, EXTRAS, load_daily
from .universe import swing_symbols

K, HURDLE, CUTOFF = 10, 0.06, pd.Timestamp("2023-01-01")


def simulate(close: pd.DataFrame, bench: pd.Series, *, use_abs: bool, mode: str, one_way: float, seed: int = 0) -> pd.Series:
    rets = close.pct_change().fillna(0.0)
    mom = close.shift(21) / close.shift(252) - 1
    bmom = bench / bench.shift(252) - 1
    rb = close.groupby([close.index.year, close.index.month]).tail(1).index          # last trading day of each month
    rng = np.random.default_rng(seed)
    w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    cur = pd.Series(0.0, index=close.columns)
    sig_days = {d: i for i, d in enumerate(close.index)}
    for d in rb:
        i = sig_days[d]
        if i + 1 >= len(close) or not np.isfinite(bmom.iloc[i]):
            continue
        if use_abs and bmom.iloc[i] <= HURDLE:
            new = pd.Series(0.0, index=close.columns)
        else:
            m = mom.iloc[i].dropna()
            if len(m) < K:
                continue
            pick = m.nlargest(K).index if mode == "rank" else pd.Index(rng.choice(m.index, K, replace=False))
            new = pd.Series(0.0, index=close.columns)
            new[pick] = 1.0 / K
        w.iloc[i + 1:] = new.values                                             # effective from the next session's returns
        cur = new
    w = w.shift(1).fillna(0.0)                                                  # trade at close t+1, earn from t+2
    gross = (w * rets).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(0.0)
    return gross - turn * one_way


def main() -> dict:
    data = load_daily(swing_symbols())
    bench = data[BENCH_NAME]["close"]
    skip = {BENCH_NAME, *EXTRAS}
    close = pd.concat({s: d["close"] for s, d in data.items() if s not in skip}, axis=1).sort_index().ffill(limit=3)
    close = close[close.index >= bench.index[0]]
    one_way = CostModel.cnc(notional=50_000.0).total_fraction() / 2
    runs = {
        "dual_momentum (rank + cash rule)": simulate(close, bench, use_abs=True, mode="rank", one_way=one_way),
        "relative only (no cash rule)": simulate(close, bench, use_abs=False, mode="rank", one_way=one_way),
        "cash rule + RANDOM top-K pick": pd.concat([simulate(close, bench, use_abs=True, mode="rand", one_way=one_way, seed=s) for s in range(10)], axis=1).mean(axis=1),
    }
    nb = bench.pct_change().fillna(0.0)
    ew = close.pct_change().mean(axis=1).fillna(0.0)
    runs["NIFTY buy&hold"], runs["equal-weight universe"] = nb, ew
    out = {}
    for name, s in runs.items():
        full, pre, ho = s[s.index >= pd.Timestamp("2018-01-01")], s[(s.index >= pd.Timestamp("2018-01-01")) & (s.index < CUTOFF)], s[s.index >= CUTOFF]
        yr = {int(y): round(float((1 + g).prod() - 1) * 100, 1) for y, g in full.groupby(full.index.year)}
        out[name] = {"since_2018": equity_stats(full), "pre_2023": equity_stats(pre), "holdout_2023+": equity_stats(ho), "by_year_pct": yr}
    p = Path(__file__).resolve().parents[1] / "models" / "dual_momentum_report.json"
    p.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    r = main()
    for n, v in r.items():
        print(f"\n{n}")
        for k in ("since_2018", "pre_2023", "holdout_2023+"):
            e = v[k]; print(f"  {k:14s} CAGR {e['cagr']*100:5.1f}%  Sharpe {e['sharpe']:.2f}  maxDD {e['max_dd']*100:6.1f}%")
        print("  by year %:", v["by_year_pct"])
