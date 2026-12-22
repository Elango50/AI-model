"""Lower-turnover test: monthly-rebalanced top-K by the cross-sectional model, with a market gate and volatility targeting.

Why: at ~0.40% round trip, weekly rebalancing burns the edge. Monthly rebalancing keeps most names (turnover is charged,
not the full round trip), and volatility targeting cuts exposure when risk is high. Everything is walk-forward (model for
year Y trained only on labels that ended before Y) and net of costs on actual turnover.
Compared against: plain 12-1 style momentum (no ML), the equal-weight universe, and NIFTY buy-and-hold.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import xsec_rank
from .costs import CostModel
from .xsec_rank import MKT_FEATS, STOCK_FEATS

ROOT = Path(__file__).resolve().parents[1]
H, K, TARGET_VOL = 21, 20, 0.12


def _stats(s: pd.Series, ppy: float = 12.0) -> dict:
    sd = s.std(ddof=1)
    eq = (1 + s).cumprod()
    return {"periods": int(len(s)), "cagr_pct": round(float((eq.iloc[-1] ** (ppy / len(s)) - 1) * 100), 1),
            "sharpe": round(float(s.mean() / sd * np.sqrt(ppy)), 2) if sd > 0 else 0.0,
            "vol_pct": round(float(sd * np.sqrt(ppy) * 100), 1),
            "max_dd_pct": round(float((eq / eq.cummax() - 1).min() * 100), 1), "hit_pct": round(float((s > 0).mean() * 100), 1)}


def _book(day_sel: dict, cost_rt: float, weights_fn=None) -> pd.Series:
    """day_sel: {rebalance_date: (names list, gross fwd return of equal-weight basket)}; charge RT cost on replaced weight."""
    out, prev = {}, set()
    for d, (names, gross) in day_sel.items():
        cur = set(names)
        replaced = len(cur - prev) / max(len(cur), 1) if prev else 1.0
        out[d] = gross - cost_rt * replaced
        prev = cur
    return pd.Series(out)


def run() -> dict:
    xsec_rank.H = H
    p, bench = xsec_rank.build_panel()
    feats = STOCK_FEATS + MKT_FEATS
    rt = CostModel.cnc().total_fraction()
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
    oos = pd.concat(parts, ignore_index=True)
    cal = np.sort(oos["date"].unique())
    reb = cal[::H]
    ml, mom, uni, up_flag = {}, {}, {}, {}
    for d in reb:
        day = oos[oos["date"] == d].dropna(subset=["fwd"])
        if len(day) < 40:
            continue
        ml[d] = (day.nlargest(K, "score")["symbol"].tolist(), float(day.nlargest(K, "score")["fwd"].mean()))
        mm = day.assign(m=day["ret120"] - day["ret20"]).nlargest(K, "m")      # rank-normalised 12-1 style momentum
        mom[d] = (mm["symbol"].tolist(), float(mm["fwd"].mean()))
        uni[d] = (day["symbol"].tolist(), float(day["fwd"].mean()))
        up_flag[d] = bool(day["nifty_up"].iloc[0])
    s_ml, s_mom, s_uni = _book(ml, rt), _book(mom, rt), _book(uni, rt)
    gate = pd.Series(up_flag)
    s_ml_g = s_ml.where(gate, 0.0)
    # volatility targeting on the gated ML book: exposure from realised vol of PRIOR months only
    vol = s_ml_g.rolling(6, min_periods=4).std().shift(1) * np.sqrt(12)
    expo = (TARGET_VOL / vol).clip(upper=1.0).fillna(1.0)
    s_ml_gv = s_ml_g * expo
    nb = bench["close"]
    nifty = pd.Series({d: float(nb.shift(-H).loc[d] / nb.loc[d] - 1) for d in s_ml.index if d in nb.index}).dropna()
    idx = s_ml.index.intersection(nifty.index)
    res = {"generated_at": datetime.now().isoformat(timespec="seconds"), "H": H, "K": K, "target_vol": TARGET_VOL,
           "round_trip_cost_pct": round(rt * 100, 3), "period": [str(pd.Timestamp(idx[0]).date()), str(pd.Timestamp(idx[-1]).date())],
           "avg_monthly_turnover_pct": round(float(np.mean([1 - len(set(a[0]) & set(b[0])) / K for a, b in zip(list(ml.values())[:-1], list(ml.values())[1:])]) * 100), 1),
           "nifty_buy_hold": _stats(nifty.loc[idx]), "universe_equal_weight": _stats(s_uni.loc[idx]),
           "momentum_12_1_no_ml": _stats(s_mom.loc[idx]), "ml_top20": _stats(s_ml.loc[idx]),
           "ml_top20_market_gated": _stats(s_ml_g.loc[idx]), "ml_gated_vol_targeted": _stats(s_ml_gv.loc[idx])}
    # robustness: year-by-year, +50% cost stress, and how much of the book is a handful of names
    yr = lambda ser: ser.groupby(pd.to_datetime(ser.index).year).apply(lambda x: round(float(((1 + x).prod() - 1) * 100), 1)).to_dict()
    res["by_year_pct"] = {"nifty": yr(nifty.loc[idx]), "universe_ew": yr(s_uni.loc[idx]), "ml_gated": yr(s_ml_g.loc[idx]), "ml_gated_vol": yr(s_ml_gv.loc[idx])}
    s_stress = _book(ml, rt * 1.5).where(gate, 0.0) * expo
    res["ml_gated_vol_targeted_cost_plus50pct"] = _stats(s_stress.loc[idx])
    names = pd.Series([n for v in ml.values() for n in v[0]]).value_counts()
    res["top_names_share_of_picks_pct"] = {k: round(float(v / names.sum() * 100), 1) for k, v in names.head(8).items()}
    ex = (s_ml_gv.loc[idx] - nifty.loc[idx])
    res["gated_vol_targeted_excess_vs_nifty_per_month_pct"] = round(float(ex.mean() * 100), 3)
    res["excess_tstat"] = round(float(ex.mean() / (ex.std(ddof=1) / np.sqrt(len(ex)))), 2)
    (ROOT / "models" / "portfolio_lab_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
