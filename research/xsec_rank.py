"""Cross-sectional ML screener prototype (swing): rank the universe by predicted 5-day forward return.

Stage-1 of the proposed funnel. Walk-forward by year, purged (labels end before the test year), features rank-normalised
per date, market-direction gate, top-K long-only, weekly rebalance, full round-trip cost charged every rebalance.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from core.config import load_universe
from .costs import CostModel
from .data import BENCH_NAME, EXTRAS, load_daily
from .strategies import market_context, prepare

ROOT = Path(__file__).resolve().parents[1]
H = 5          # holding sessions
K = 10         # names held
STOCK_FEATS = ["ret5", "ret20", "ret60", "ret120", "rs20", "rs60", "dist_sma50", "dist_sma200", "atr_pct", "vol_ratio",
               "close_loc", "dist_52w_high", "rsi14", "rsi2", "log_turnover", "gap", "range_contr"]
MKT_FEATS = ["nifty_ret20", "vix_level", "vix_chg5", "breadth50"]


def build_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    uni = [u.symbol for u in load_universe()]
    data = load_daily(uni)
    bench = data[BENCH_NAME]
    ctx = market_context(data)
    skip = {BENCH_NAME, *EXTRAS}
    rows = []
    nb = bench["close"]
    for s, d in data.items():
        if s in skip or len(d) < 400:
            continue
        f = prepare(d, nb, ctx)
        c = f["close"]
        x = pd.DataFrame(index=f.index)
        x["symbol"] = s
        for n in (5, 20, 60, 120):
            x[f"ret{n}"] = c.pct_change(n)
        x["rs20"] = x["ret20"] - nb.reindex(f.index).pct_change(20)
        x["rs60"] = f["rs60"]
        x["dist_sma50"], x["dist_sma200"] = c / f["sma50"] - 1, c / f["sma200"] - 1
        x["atr_pct"], x["vol_ratio"], x["close_loc"] = f["atr14"] / c, f["vol_ratio"], f["close_loc"]
        x["dist_52w_high"] = c / c.rolling(252).max() - 1
        x["rsi14"], x["rsi2"] = f["rsi14"], f["rsi2"]
        x["log_turnover"] = np.log1p(f["turnover20"])
        x["gap"] = f["open"] / c.shift(1) - 1
        x["range_contr"] = f["atr14"] / f["atr50"]
        x["liquid"] = f["liquid"].astype(bool)
        # label: enter next open, exit close H sessions after signal -> realised, tradable return
        x["fwd"] = c.shift(-H) / f["open"].shift(-1) - 1
        x["label_end"] = pd.Series(f.index, index=f.index).shift(-H)
        for col in ("nifty_ret20", "vix_level", "vix_chg5"):
            x[col] = ctx[col].reindex(f.index).ffill()
        x["nifty_up"] = ctx["nifty_up"].reindex(f.index).ffill().astype(bool)
        above = (c > f["sma50"]).astype(float)
        x["_above"] = above
        rows.append(x.reset_index().rename(columns={"index": "date", "d": "date"}))
    p = pd.concat(rows, ignore_index=True)
    p["breadth50"] = p.groupby("date")["_above"].transform("mean")
    p = p[p["liquid"]].drop(columns=["_above", "liquid"])
    # cross-sectional rank-normalise stock features per date (removes regime scale, keeps relative strength)
    g = p.groupby("date")
    for col in STOCK_FEATS:
        p[col] = g[col].rank(pct=True)
    p["fwd_x"] = p["fwd"] - p.groupby("date")["fwd"].transform("mean")   # excess vs universe
    return p.dropna(subset=STOCK_FEATS + MKT_FEATS).reset_index(drop=True), bench


def run() -> dict:
    p, bench = build_panel()
    feats = STOCK_FEATS + MKT_FEATS
    cost = CostModel.cnc().total_fraction()
    params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, bagging_fraction=0.7,
                  bagging_freq=1, feature_fraction=0.7, lambda_l2=20.0, verbose=-1, seed=7, num_threads=4)
    out_rows, ics, folds = [], [], []
    dates_all = np.sort(p["date"].unique())
    for yr in range(2020, int(pd.Timestamp(dates_all[-1]).year) + 1):
        t0, t1 = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        tr = p[(p["label_end"] < t0 - pd.Timedelta(days=7)) & p["fwd_x"].notna()]
        te = p[(p["date"] >= t0) & (p["date"] < t1)].copy()
        if len(tr) < 20000 or te.empty:
            continue
        m = lgb.train(params, lgb.Dataset(tr[feats].astype(float), label=tr["fwd_x"].clip(-0.25, 0.25)), num_boost_round=200)
        te["score"] = m.predict(te[feats].astype(float))
        out_rows.append(te)
        valid = te.dropna(subset=["fwd_x"])
        ic = valid.groupby("date").apply(lambda g: stats.spearmanr(g["score"], g["fwd_x"])[0], include_groups=False).dropna()
        ics.append(ic)
        folds.append({"year": yr, "train_rows": len(tr), "mean_rank_IC": round(float(ic.mean()), 4)})
    oos = pd.concat(out_rows, ignore_index=True)
    ic_all = pd.concat(ics)
    ic_t = float(ic_all.mean() / (ic_all.std(ddof=1) / np.sqrt(len(ic_all) / H)))  # overlapping labels -> adjust ~H
    cal = np.sort(oos["date"].unique())
    reb = cal[::H]
    res = {"gated": [], "ungated": [], "universe": []}
    for d in reb:
        day = oos[(oos["date"] == d)].dropna(subset=["fwd"])
        if len(day) < 30:
            continue
        top = day.nlargest(K, "score")
        gross = float(top["fwd"].mean())
        up = bool(day["nifty_up"].iloc[0])
        res["ungated"].append((d, gross - cost))
        res["gated"].append((d, (gross - cost) if up else 0.0))
        res["universe"].append((d, float(day["fwd"].mean()) - cost))
    def stat(v):
        s = pd.Series([x[1] for x in v], index=[x[0] for x in v])
        ppy = 252 / H
        sd = s.std(ddof=1)
        eq = (1 + s).cumprod()
        return {"periods": len(s), "mean_per_period_pct": round(float(s.mean() * 100), 3),
                "sharpe": round(float(s.mean() / sd * np.sqrt(ppy)), 2) if sd > 0 else 0.0,
                "cagr_pct": round(float((eq.iloc[-1] ** (ppy / len(s)) - 1) * 100), 1),
                "max_dd_pct": round(float((eq / eq.cummax() - 1).min() * 100), 1),
                "hit_rate_pct": round(float((s > 0).mean() * 100), 1)}
    gp = pd.Series([x[1] for x in res["ungated"]]) - pd.Series([x[1] for x in res["universe"]])
    summary = {"generated_at": datetime.now().isoformat(timespec="seconds"), "H": H, "K": K,
               "round_trip_cost_pct": round(cost * 100, 3), "mean_rank_IC": round(float(ic_all.mean()), 4),
               "IC_tstat_adj": round(ic_t, 2), "ic_positive_pct": round(float((ic_all > 0).mean() * 100), 1),
               "top_vs_universe_excess_per_period_pct": round(float(gp.mean() * 100), 3),
               "excess_tstat": round(float(gp.mean() / (gp.std(ddof=1) / np.sqrt(len(gp)))), 2),
               "topK_ungated": stat(res["ungated"]), "topK_market_gated": stat(res["gated"]),
               "universe_equal_weight": stat(res["universe"]), "folds": folds}
    imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
    summary["top_features"] = {k: round(float(v / imp.sum()), 3) for k, v in imp.head(8).items()}
    (ROOT / "models" / "xsec_rank_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
