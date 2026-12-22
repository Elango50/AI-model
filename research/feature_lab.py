"""Does new information improve the false-breakout model? Same events, same folds, same model; only features differ.

Variants (all trained on 2020+ events only, because delivery data starts Dec 2019, so the comparison is apples-to-apples):
  base            the 25 price-action/market features in production
  +delivery       + NSE delivery-% features (accumulation vs churn)
  +gap            + predicted overnight gap (global cues) and its interaction with the breakout
  +both
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import delivery, gap_model
from .false_breakout import FEATURES, build_events, roc_auc_score, walk_forward_ml, summarize

ROOT = Path(__file__).resolve().parents[1]
DELIV = ["deliv_per", "deliv_rel20", "deliv_chg5", "deliv_x_vol"]
GAP = ["pred_gap_pct", "gap_agree"]


def add_features(ev: pd.DataFrame) -> pd.DataFrame:
    d = delivery.load()
    if d.empty:
        raise RuntimeError("no delivery data: run `python -m research.delivery` first")
    d = d.sort_values(["symbol", "d"])
    g = d.groupby("symbol")["deliv_per"]
    d["deliv_rel20"] = d["deliv_per"] / g.transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    d["deliv_chg5"] = d["deliv_per"] - g.transform(lambda s: s.shift(5))
    ev = ev.merge(d[["d", "symbol", "deliv_per", "deliv_rel20", "deliv_chg5"]].rename(columns={"d": "signal_date"}),
                  on=["signal_date", "symbol"], how="left")
    ev["deliv_x_vol"] = ev["deliv_rel20"] * ev["vol_ratio"]
    pred, _ = gap_model.walk_forward(first_test_year=2020)
    # the gap that matters for a signal on day t is the one at the OPEN OF t+1: the model's prediction for t+1
    nxt = pred.shift(-1)
    ev["pred_gap_pct"] = nxt.reindex(ev["signal_date"]).to_numpy() * 100
    ev["gap_agree"] = np.sign(ev["pred_gap_pct"])
    return ev


def run() -> dict:
    ev, cal = build_events()
    ev = add_features(ev)
    cov = float(ev.loc[ev["signal_date"] >= "2020-06-01", "deliv_per"].notna().mean())
    print(f"events {len(ev)}; delivery coverage since mid-2020: {cov:.0%}; pred-gap coverage: {ev['pred_gap_pct'].notna().mean():.0%}")
    sets = {"base": FEATURES, "+delivery": FEATURES + DELIV, "+gap": FEATURES + GAP, "+both": FEATURES + DELIV + GAP}
    out, start = {}, pd.Timestamp("2023-01-01")
    for name, feats in sets.items():
        oos, folds = walk_forward_ml(ev, first_test_year=2023, features=feats, min_train_date="2020-06-01")
        auc = float(np.nanmean([f["auc_false"] for f in folds]))
        ml = oos[oos["ml_keep"]]
        s = summarize(name, ml, cal, start, 40, 1e-4)
        out[name] = {"auc": round(auc, 4), "folds": [f["auc_false"] for f in folds], "kept_trades": int(len(ml)),
                     "accepted_false_pct": round(float(ml["false_bo"].mean() * 100), 1),
                     "rejected_false_pct": round(float(oos[~oos["ml_keep"]]["false_bo"].mean() * 100), 1),
                     "exp_r": round(float(s["exp_r"]), 3), "pf": round(float(s["pf"]), 2), "avg_ret_pct": round(float(s["avg_ret_pct"]), 3)}
        print(name, out[name])
    # univariate sanity checks (is the raw signal there?)
    sub = ev[ev["signal_date"] >= "2020-06-01"].dropna(subset=["deliv_per"])
    out["univariate"] = {
        "auc_deliv_rel20_vs_false": round(roc_auc_score(sub["false_bo"].dropna(), -sub["deliv_rel20"].fillna(sub["deliv_rel20"].median())), 3),
        "false_rate_high_delivery_pct": round(float(sub[sub["deliv_rel20"] >= sub["deliv_rel20"].quantile(0.7)]["false_bo"].mean() * 100), 1),
        "false_rate_low_delivery_pct": round(float(sub[sub["deliv_rel20"] <= sub["deliv_rel20"].quantile(0.3)]["false_bo"].mean() * 100), 1),
        "false_rate_gap_up_pct": round(float(ev[ev["pred_gap_pct"] > 0.15]["false_bo"].mean() * 100), 1),
        "false_rate_gap_down_pct": round(float(ev[ev["pred_gap_pct"] < -0.15]["false_bo"].mean() * 100), 1)}
    print(out["univariate"])
    (ROOT / "models" / "feature_lab_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
