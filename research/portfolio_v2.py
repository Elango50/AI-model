"""Revised swing strategy: monthly ML-ranked rotation portfolio, tested more strictly than portfolio_lab.

Changes vs portfolio_lab (which used ONE rebalance calendar, so its result could be start-date luck):
  * every variant is evaluated on several staggered monthly calendars (offsets) and the WORST is reported too
  * a hold-buffer (keep a name while it stays in the top-B) cuts turnover and therefore cost
  * the benchmark that matters is the equal-weight universe (same survivorship bias as the picks), not only NIFTY
  * all variants tried are counted; the headline needs a t-stat that survives that many trials (Bonferroni), not 2.0
The main variant (K=20, buffer 10, market gate on) was fixed BEFORE seeing results; the other 7 are reported for honesty.
Walk-forward: the model for year Y only sees labels that ended before Y. Costs: CNC round trip on replaced weight.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from core import clock
from . import xsec_rank
from .costs import CostModel
from .xsec_rank import MKT_FEATS, STOCK_FEATS

ROOT = Path(__file__).resolve().parents[1]
H = 21
OFFSETS = (0, 3, 6, 9, 12, 15, 18)
MAIN = {"K": 20, "buffer": 10, "gate": True}


def _oos_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    xsec_rank.H = H
    p, bench = xsec_rank.build_panel()
    feats = STOCK_FEATS + MKT_FEATS
    params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, bagging_fraction=0.7,
                  bagging_freq=1, feature_fraction=0.7, lambda_l2=20.0, verbose=-1, seed=7, num_threads=4)
    parts = []
    for yr in range(2020, int(p["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        tr = p[(p["label_end"] < t0 - pd.Timedelta(days=7)) & p["fwd_x"].notna()]
        te = p[(p["date"] >= t0) & (p["date"] < t1)].copy()
        if len(tr) < 20000 or te.empty:
            continue
        m = lgb.train(params, lgb.Dataset(tr[feats].astype(float), label=tr["fwd_x"].clip(-0.4, 0.4)), num_boost_round=200)
        te["score"] = m.predict(te[feats].astype(float))
        parts.append(te)
    return pd.concat(parts, ignore_index=True), bench


def simulate(oos: pd.DataFrame, K: int, buffer: int, gate: bool, offset: int, rt: float, cost_mult: float = 1.0) -> pd.Series:
    cal = np.sort(oos["date"].unique())
    by_day = {d: g for d, g in oos.groupby("date")}
    out, held = {}, []
    for d in cal[offset::H]:
        day = by_day[d].dropna(subset=["fwd"])
        if len(day) < 40:
            continue
        ranked = day.sort_values("score", ascending=False)["symbol"].tolist()
        keep = [s for s in held if s in ranked[: K + buffer]][:K]
        new = keep + [s for s in ranked if s not in keep][: K - len(keep)]
        fwd = day.set_index("symbol")["fwd"]
        gross = float(fwd.reindex(new).mean())
        replaced = len(set(new) - set(held)) / K if held else 1.0
        r = gross - rt * cost_mult * replaced
        if gate and not bool(day["nifty_up"].iloc[0]):
            r, new = 0.0 - (rt * cost_mult * len(held) / K if held else 0.0), []       # go to cash: pay to exit
        out[d] = r
        held = new
    return pd.Series(out)


def _ew(oos: pd.DataFrame, offset: int, rt: float) -> pd.Series:
    cal = np.sort(oos["date"].unique())
    r = {}
    for d in cal[offset::H]:
        day = oos[oos["date"] == d].dropna(subset=["fwd"])
        if len(day) >= 40:
            r[d] = float(day["fwd"].mean())
    s = pd.Series(r)
    s.iloc[1:] = s.iloc[1:]                    # buy-and-hold equal weight: no turnover charged after the first period
    s.iloc[0] -= rt
    return s


def _stats(s: pd.Series) -> dict:
    ppy = 252 / H
    sd = s.std(ddof=1)
    eq = (1 + s).cumprod()
    return {"cagr_pct": round(float((eq.iloc[-1] ** (ppy / len(s)) - 1) * 100), 1), "sharpe": round(float(s.mean() / sd * np.sqrt(ppy)), 2) if sd > 0 else 0.0,
            "max_dd_pct": round(float((eq / eq.cummax() - 1).min() * 100), 1), "months": int(len(s))}


def run() -> dict:
    oos, bench = _oos_scores()
    rt = CostModel.cnc().total_fraction()
    nb = bench["close"]
    variants = [dict(K=k, buffer=b, gate=g) for k, b, g in itertools.product((10, 20), (0, 10), (False, True))]
    rows = []
    for v in variants:
        per = [simulate(oos, v["K"], v["buffer"], v["gate"], o, rt) for o in OFFSETS]
        ew = [_ew(oos, o, rt) for o in OFFSETS]
        st = [_stats(s) for s in per]
        ex = [(s - e.reindex(s.index)).dropna() for s, e in zip(per, ew)]
        e0 = ex[0]
        by_year = pd.Series(per[0]).groupby(pd.to_datetime(per[0].index).year).apply(lambda x: float(((1 + x).prod() - 1) * 100))
        by_year_ew = pd.Series(ew[0]).groupby(pd.to_datetime(ew[0].index).year).apply(lambda x: float(((1 + x).prod() - 1) * 100))
        rows.append({**v, "main": v == MAIN,
                     "cagr_mean_pct": round(float(np.mean([x["cagr_pct"] for x in st])), 1), "cagr_worst_pct": min(x["cagr_pct"] for x in st),
                     "sharpe_mean": round(float(np.mean([x["sharpe"] for x in st])), 2), "sharpe_worst": min(x["sharpe"] for x in st),
                     "max_dd_worst_pct": min(x["max_dd_pct"] for x in st),
                     "excess_vs_ew_per_month_pct": round(float(np.mean([x.mean() for x in ex]) * 100), 3),
                     "excess_vs_ew_tstat_offset0": round(float(e0.mean() / (e0.std(ddof=1) / np.sqrt(len(e0)))), 2),
                     "years_beating_ew": f"{int((by_year > by_year_ew.reindex(by_year.index)).sum())}/{len(by_year)}",
                     "by_year_pct": {int(k): round(float(x), 1) for k, x in by_year.items()}})
    main = next(r for r in rows if r["main"])
    s_stress = simulate(oos, MAIN["K"], MAIN["buffer"], MAIN["gate"], 0, rt, cost_mult=1.5)
    # buy-and-hold references on the same calendar
    ew0, nifty = _ew(oos, 0, rt), pd.Series({d: float(nb.shift(-H).loc[d] / nb.loc[d] - 1) for d in _ew(oos, 0, rt).index if d in nb.index}).dropna()
    n_trials = len(variants)
    need_t = 2.5 if n_trials <= 8 else 2.8
    verdict = "PASS" if (main["excess_vs_ew_tstat_offset0"] >= need_t and main["sharpe_worst"] >= 0.8 and main["cagr_worst_pct"] > _stats(ew0)["cagr_pct"]) else "NOT_PROVEN"
    res = {"generated_at": clock.stamp(), "H": H, "offsets": list(OFFSETS), "round_trip_cost_pct": round(rt * 100, 3), "n_variants_tried": n_trials,
           "required_tstat_after_multiple_testing": need_t, "main_variant": MAIN, "verdict": verdict, "main": main,
           "main_cost_plus50pct": _stats(s_stress), "equal_weight_universe": _stats(ew0), "nifty_buy_hold": _stats(nifty.loc[nifty.index.intersection(ew0.index)]),
           "variants": rows,
           "caveats": ["Universe = today's Nifty-100: survivorship bias flatters picks AND the equal-weight benchmark; excess vs equal-weight is the fair number",
                       "Monthly closes assumed fillable; no market impact modelled (fine at small size)", "~6.5 years out of sample: few independent months"]}
    (ROOT / "models" / "portfolio_v2_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
