"""Pre-registered hold-out re-test of the MA-Stack strategy.

Protocol (fixed BEFORE looking at the hold-out): pick the parameter set from the 2 grid configs using ONLY trades
entered before CUTOFF; then evaluate that single config on trades entered on/after CUTOFF, against (a) NIFTY buy&hold,
(b) equal-weight universe buy&hold, (c) 20 random-entry placebos with identical exits and the same number of signals,
(d) +50% cost stress, (e) per-year results.  No tuning after the hold-out is seen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import equity_stats, portfolio_series, simulate_symbol, trade_stats
from .costs import CostModel
from .data import BENCH_NAME, EXTRAS, load_daily
from .strategies import STRATEGIES, market_context, prepare
from .universe import swing_symbols

CUTOFF = pd.Timestamp("2023-01-01")


def _trades(feats, st, p, cost, entry_override=None):
    rows = []
    for sym, f in feats.items():
        e = st.build(f, p, sym)[0] if entry_override is None else entry_override(sym, f)
        rows += simulate_symbol(sym, f, e, None, stop_atr=p["stop_atr"], rr=p.get("rr"), maxhold=p["maxhold"], cost=cost)
    return pd.DataFrame(rows)


def main() -> dict:
    uni = swing_symbols()
    data = load_daily(uni)
    bench = data[BENCH_NAME]
    cal = bench.index
    ctx = market_context(data)
    skip = {BENCH_NAME, *EXTRAS}
    feats = {s: prepare(d, bench["close"], ctx) for s, d in data.items() if s not in skip and len(d) > 300}
    cost = CostModel.cnc(notional=50_000.0)
    st = next(s for s in STRATEGIES if s.name == "lib_ma_stack")

    per = {}
    for p in st.grid:
        t = _trades(feats, st, p, cost)
        pre = t[t["entry_date"] < CUTOFF]
        per[json.dumps(p)] = (p, t, trade_stats(pre))
    chosen_key = max(per, key=lambda k: per[k][2]["exp_r"])
    p, t, pre_stats = per[chosen_key]
    ho = t[t["entry_date"] >= CUTOFF].copy()
    daily, _ = portfolio_series(ho, cal)
    daily = daily[daily.index >= CUTOFF]
    eq = equity_stats(daily)
    ts = trade_stats(ho)
    stress = trade_stats(ho, extra_cost=0.5 * cost.total_fraction())

    nb = bench["close"].pct_change().fillna(0.0)
    nb = nb[nb.index >= CUTOFF]
    ew = pd.concat({s: f["close"].pct_change() for s, f in feats.items()}, axis=1)
    ew = ew[ew.index >= CUTOFF].mean(axis=1).fillna(0.0)

    # placebos: same count of random signals (liquid days), same exits
    plc = []
    for seed in range(20):
        def rnd(sym, f, seed=seed):
            r = np.random.default_rng(seed * 1000 + (hash(sym) % 997))
            return (r.random(len(f)) < 0.012) & f["liquid"].to_numpy(bool)
        pt = _trades(feats, st, p, cost, entry_override=rnd)
        ph = pt[pt["entry_date"] >= CUTOFF]
        plc.append(trade_stats(ph)["exp_r"])
    plc = np.array(plc)

    yrs = {}
    for y, g in ho.groupby(pd.to_datetime(ho["entry_date"]).dt.year):
        yrs[int(y)] = {"trades": int(len(g)), **{k: round(v, 3) for k, v in trade_stats(g).items() if k in ("exp_r", "pf")}}

    res = {"chosen": p, "pre_cutoff": pre_stats, "holdout_period": [str(CUTOFF.date()), str(cal[-1].date())],
           "holdout_trades": ts, "holdout_stress_50pct_costs": stress, "holdout_portfolio": eq,
           "nifty_buy_hold": equity_stats(nb), "equal_weight_universe": equity_stats(ew),
           "placebo_exp_r_mean": float(plc.mean()), "placebo_exp_r_p95": float(np.percentile(plc, 95)),
           "by_year": yrs}
    out = Path(__file__).resolve().parents[1] / "models" / "ma_stack_retest.json"
    out.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=float))
    sys.exit(0)
