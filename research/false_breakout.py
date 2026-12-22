"""Pre-trade FALSE-BREAKOUT classifier.

Every permissive breakout (close beyond the prior 20d high in an uptrend) becomes an event. Label = FALSE if any of the
next 3 closes falls back below the breakout level (pure price-action definition). A LightGBM model scores each event
from information available at the signal close only; events predicted false are SKIPPED before any order is placed.
Trades use a fixed bracket (stop below structure, 2R target, 10d time stop): no after-entry management.

Evaluated by purged walk-forward (train on events fully resolved before the test year; cutoff picked on the last
train year; model never sees the test period). Compare: all breakouts vs rule-filtered vs ML-filtered.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .universe import swing_symbols
from .backtest import equity_stats, portfolio_series, simulate_symbol, trade_stats
from .costs import CostModel
from .data import BENCH_NAME, EXTRAS, load_daily
from .strategies import market_context, prepare
from .validation import bootstrap_mean_ci, deflated_sharpe

ROOT = Path(__file__).resolve().parents[1]
FAIL_DAYS = 3
FEATURES = [
    "brk_margin", "close_loc", "body_frac", "upper_wick", "vol_ratio", "touches", "range_contraction", "gap_atr",
    "dist_sma50", "dist_sma200", "rs60", "ret5", "ret20", "extension", "atr_pct", "base_days",
    "nifty_ret20", "nifty_dist50", "spx_ret5", "vix_level", "vix_chg5", "nifty_up", "spx_ok", "breadth50",
    "recent_false_rate",
]


def event_features(f: pd.DataFrame, pos: np.ndarray) -> pd.DataFrame:
    """Feature rows for signal bars at integer positions `pos` (shared by training and live scoring => no drift)."""
    ev = pd.DataFrame(index=range(len(pos)))
    c = f["close"].to_numpy(float)
    atr = f["atr14"]
    a = atr.to_numpy(float)
    o, h, l = f["open"].to_numpy(float), f["high"].to_numpy(float), f["low"].to_numpy(float)
    rows = f.iloc[pos]
    ev["brk_margin"] = (rows["close"].to_numpy() - rows["hh20"].to_numpy()) / a[pos]
    ev["close_loc"] = rows["close_loc"].to_numpy()
    ev["body_frac"] = rows["body_frac"].to_numpy()
    ev["upper_wick"] = (h[pos] - np.maximum(o[pos], c[pos])) / np.maximum(h[pos] - l[pos], 1e-9)
    ev["vol_ratio"] = rows["vol_ratio"].to_numpy()
    ev["touches"] = rows["touches"].to_numpy()
    ev["range_contraction"] = (rows["atr14"] / rows["atr50"]).to_numpy()
    ev["gap_atr"] = (o[pos] - np.r_[np.nan, c[:-1]][pos]) / a[pos]
    ev["dist_sma50"] = (rows["close"] / rows["sma50"] - 1).to_numpy()
    ev["dist_sma200"] = (rows["close"] / rows["sma200"] - 1).to_numpy()
    ev["rs60"] = rows["rs60"].to_numpy()
    ev["ret5"] = rows["ret5"].to_numpy()
    ev["ret20"] = f["close"].pct_change(20).to_numpy()[pos]
    ev["extension"] = (rows["close"].to_numpy() - rows["hh20"].to_numpy()) / a[pos]
    ev["atr_pct"] = (rows["atr14"] / rows["close"]).to_numpy()
    ev["base_days"] = (f["high"] >= 0.97 * f["hh20"]).astype(float).rolling(40).sum().shift(1).to_numpy()[pos]
    for col in ("nifty_ret20", "nifty_dist50", "spx_ret5", "vix_level", "vix_chg5"):
        ev[col] = rows[col].to_numpy(float) if col in rows else np.nan
    for col in ("nifty_up", "spx_ok"):
        ev[col] = rows[col].astype(float).to_numpy()
    return ev


def _events_for_symbol(sym: str, f: pd.DataFrame, cost: CostModel) -> pd.DataFrame:
    c = f["close"].to_numpy(float)
    lvl = f["hh20"].to_numpy(float)
    atr = f["atr14"]
    cond = (
        (f["close"] > f["hh20"] + 0.1 * atr) & (f["close"] > f["sma200"]) & f["liquid"] & (f["close"] > f["sma50"])
    ).fillna(False).to_numpy(bool)
    trades = simulate_symbol(sym, f, cond, None, stop_atr=2.0, rr=2.0, maxhold=10, cost=cost, level=lvl,
                             buf_atr=0.5, max_risk_atr=2.5)
    if not trades:
        return pd.DataFrame()
    ev = pd.DataFrame(trades)
    pos = f.index.get_indexer(ev["signal_date"])
    n = len(f)
    false = np.zeros(len(ev), bool)
    resolve = []
    for k, i in enumerate(pos):
        seg = c[i + 1 : i + 1 + FAIL_DAYS]
        false[k] = bool((seg < lvl[i]).any())
        resolve.append(f.index[min(i + FAIL_DAYS, n - 1)])
    ev["false_bo"] = false
    ev["resolve_date"] = resolve
    ev = pd.concat([ev, event_features(f, pos)], axis=1)
    return ev


def build_events(years: int | None = None) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    uni = swing_symbols()
    data = load_daily(uni)
    bench = data[BENCH_NAME]
    ctx = market_context(data)
    skip = {BENCH_NAME, *EXTRAS}
    feats = {s: prepare(d, bench["close"], ctx) for s, d in data.items() if s not in skip and len(d) > 300}
    cost = CostModel.cnc()
    parts = [e for s, f in feats.items() if not (e := _events_for_symbol(s, f, cost)).empty]
    ev = pd.concat(parts, ignore_index=True)
    # breadth: share of universe above its SMA50 on the signal date
    above = pd.DataFrame({s: (f["close"] > f["sma50"]) for s, f in feats.items()}).reindex(bench.index).astype(float)
    ev["breadth50"] = above.mean(axis=1).reindex(ev["signal_date"]).to_numpy()
    # market-wide recent false-breakout rate, using ONLY events already resolved before the signal date
    daily = ev.groupby("resolve_date")["false_bo"].agg(["sum", "count"]).reindex(bench.index, fill_value=0)
    roll = daily.rolling(30, min_periods=1).sum().shift(1)
    rate = (roll["sum"] / roll["count"].replace(0, np.nan)).fillna(ev["false_bo"].mean())
    ev["recent_false_rate"] = rate.reindex(ev["signal_date"]).to_numpy()
    return ev.sort_values("signal_date").reset_index(drop=True), bench.index


def rule_filter(ev: pd.DataFrame) -> pd.Series:
    """Hand-written senior-trader screen (what a discretionary trader would eyeball)."""
    return (
        (ev["brk_margin"] >= 0.25) & (ev["close_loc"] >= 0.70) & (ev["body_frac"] >= 0.50) & (ev["vol_ratio"] >= 1.5)
        & (ev["touches"] >= 2) & (ev["extension"] <= 1.5) & (ev["rs60"] > 0) & (ev["nifty_up"] > 0)
    )


def roc_auc_score(y, p) -> float:
    y = np.asarray(y, bool)
    r = rankdata(p)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class _Model:
    def __init__(self, booster):
        self.booster_ = booster

    def predict_proba(self, x):
        p = self.booster_.predict(x.astype(float))
        return np.column_stack([1 - p, p])


def _fit(x, y):
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=80, bagging_fraction=0.8,
                  bagging_freq=1, feature_fraction=0.8, lambda_l2=5.0, verbose=-1, seed=7, num_threads=4)
    return _Model(lgb.train(params, lgb.Dataset(x.astype(float), label=np.asarray(y, float)), num_boost_round=250))


def walk_forward_ml(ev: pd.DataFrame, first_test_year: int = 2020, embargo_days: int = 14, features: list[str] | None = None,
                    min_train_date: str | None = None):
    features = features or FEATURES
    if min_train_date:
        ev = ev[ev["signal_date"] >= pd.Timestamp(min_train_date)]
    kept, aucs, folds = [], [], []
    for yr in range(first_test_year, int(ev["signal_date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        train = ev[(ev["exit_date"] < t0 - pd.Timedelta(days=embargo_days))
                   & (ev["resolve_date"] < t0 - pd.Timedelta(days=embargo_days))]
        test = ev[(ev["signal_date"] >= t0) & (ev["signal_date"] < t1)]
        if len(train) < 1500 or test.empty:
            continue
        v0 = t0 - pd.DateOffset(years=1)
        fit_set, val = train[train["signal_date"] < v0], train[train["signal_date"] >= v0]
        if len(fit_set) < 800 or len(val) < 300 or fit_set["false_bo"].nunique() < 2:
            continue
        model = _fit(fit_set[features], fit_set["false_bo"])
        pv = model.predict_proba(val[features])[:, 1]
        best_c, best_v = None, -9
        for q in (0.3, 0.4, 0.5, 0.6, 0.7):
            c = float(np.quantile(pv, q))
            keep = val[pv <= c]
            if len(keep) >= 0.2 * len(val) and keep["net_ret"].mean() > best_v:
                best_c, best_v = c, float(keep["net_ret"].mean())
        pt = model.predict_proba(test[features])[:, 1]
        t = test.copy()
        t["p_false"] = pt
        t["ml_keep"] = pt <= (best_c if best_c is not None else -1)
        kept.append(t)
        auc = roc_auc_score(t["false_bo"], pt) if t["false_bo"].nunique() > 1 else float("nan")
        aucs.append(auc)
        folds.append({"year": yr, "train": len(train), "test_events": len(t), "auc_false": round(float(auc), 3),
                      "cutoff": None if best_c is None else round(best_c, 3), "kept_pct": round(float(t["ml_keep"].mean() * 100), 1)})
    return (pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()), folds


def summarize(name: str, t: pd.DataFrame, cal: pd.DatetimeIndex, start: pd.Timestamp, n_trials: int, sr_var: float) -> dict:
    d, _ = portfolio_series(t, cal, max_pos=10)
    d = d[d.index >= start]
    ts, eq = trade_stats(t), equity_stats(d)
    lo, hi = bootstrap_mean_ci(t["net_ret"].to_numpy()) if len(t) else (float("nan"),) * 2
    return {"name": name, **ts, "false_rate_pct": float(t["false_bo"].mean() * 100) if len(t) else 0.0,
            "sharpe": eq["sharpe"], "cagr": eq["cagr"], "max_dd": eq["max_dd"],
            "dsr": deflated_sharpe(d, n_trials, sr_var), "boot_p5_ret_pct": lo * 100, "boot_p95_ret_pct": hi * 100}


def main(progress=None) -> dict:
    say = progress or (lambda m: None)
    say("building breakout events from 10y of daily bars…")
    ev, cal = build_events()
    print(f"{len(ev)} breakout events, base false-breakout rate {ev['false_bo'].mean():.1%}")
    say(f"{len(ev)} events; training walk-forward model (one model per test year)…")
    oos, folds = walk_forward_ml(ev)
    say("evaluating variants and registering challenger…")
    start = pd.Timestamp(f"{folds[0]['year']}-01-01")
    base = oos
    rules = oos[rule_filter(oos)]
    ml = oos[oos["ml_keep"]]
    both = oos[rule_filter(oos) & oos["ml_keep"]]
    n_trials, sr_var = 40, 1e-4  # conservative: all tournament configs + variants counted as trials
    rows = [summarize("all_breakouts", base, cal, start, n_trials, sr_var),
            summarize("rule_screen", rules, cal, start, n_trials, sr_var),
            summarize("ml_false_bo_filter", ml, cal, start, n_trials, sr_var),
            summarize("rules_AND_ml", both, cal, start, n_trials, sr_var)]
    rejected = oos[~oos["ml_keep"]]
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "events": int(len(ev)),
           "base_false_rate_pct": float(ev["false_bo"].mean() * 100),
           "mean_oos_auc": float(np.nanmean([f["auc_false"] for f in folds])), "folds": folds, "variants": rows,
           "rejected_false_rate_pct": float(rejected["false_bo"].mean() * 100),
           "accepted_false_rate_pct": float(ml["false_bo"].mean() * 100)}
    # final model on all resolved history becomes a CHALLENGER; the registry promotes it only if it qualifies
    final = _fit(ev[FEATURES], ev["false_bo"])
    (ROOT / "models").mkdir(exist_ok=True)
    out["live_cutoff"] = next((f["cutoff"] for f in reversed(folds) if f["cutoff"] is not None), None)
    stage = ROOT / "models" / "registry" / "_staging"
    stage.mkdir(parents=True, exist_ok=True)
    final.booster_.save_model(str(stage / "model.txt"))
    from ops.model_registry import register
    out["registry"] = register(stage / "model.txt", out)
    (ROOT / "models" / "false_breakout_report.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    L = ["# False-breakout filter (pre-trade)", "", f"{out['events']} breakout events; base false rate "
         f"{out['base_false_rate_pct']:.1f}%; mean OOS AUC {out['mean_oos_auc']:.3f}; false rate among ML-accepted "
         f"{out['accepted_false_rate_pct']:.1f}% vs ML-rejected {out['rejected_false_rate_pct']:.1f}%.", "",
         "| Variant | Trades | False% | Win% | Exp R | PF | Avg ret% | Sharpe | CAGR | MaxDD | DSR | boot p5% |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['trades']} | {r['false_rate_pct']:.0f} | {r['win_rate']:.0f} | {r['exp_r']:.3f} | "
                 f"{r['pf']:.2f} | {r['avg_ret_pct']:.2f} | {r['sharpe']:.2f} | {r['cagr']:.1%} | {r['max_dd']:.0%} | "
                 f"{r['dsr']:.2f} | {r['boot_p5_ret_pct']:.2f} |")
    (ROOT / "reports" / "false_breakout.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(pd.DataFrame(folds).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
