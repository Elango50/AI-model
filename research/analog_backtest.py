"""Walk-forward test of the analog engine on the point-in-time Nifty 100 universe (close-only features)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analog.engine import FEATURES, H, AnalogEngine, build_features, build_outcomes
from .data import BENCH_NAME, load_daily
from .pit_momentum import PIT, _members

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = pd.Timestamp("2023-01-01")


def load_close() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    iv = pd.read_csv(PIT / "NIFTY100_intervals.csv")
    names = sorted(set(iv.current_symbol))
    data = load_daily(names)
    cols = {s: d["close"] for s, d in data.items() if s in set(names)}
    ex = pd.read_csv(PIT / "extra_prices.csv.gz", parse_dates=["d"])
    for s, g in ex.groupby("symbol"):
        cols.setdefault(s, g.set_index("d")["close"])
    close = pd.concat(cols, axis=1).sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    bench = data[BENCH_NAME]["close"]
    bench.index = pd.to_datetime(bench.index).tz_localize(None).normalize()
    close = close[close.index >= "2015-06-01"].ffill(limit=3)
    mem = pd.DataFrame(False, close.index, close.columns)
    # membership mask by month (cheap): recompute on first trading day of each month
    cache: dict = {}
    for d in close.index:
        key = (d.year, d.month)
        if key not in cache:
            cache[key] = _members(iv, d)
        m = [c for c in close.columns if c in cache[key]]
        mem.loc[d, m] = True
    return close, bench, mem


def spearman_by_date(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    return df.groupby("date").apply(lambda g: g[a].corr(g[b], method="spearman") if len(g) > 20 else np.nan).dropna()


def simulate(paths: np.ndarray, stop: np.ndarray, target: np.ndarray, cost: float) -> np.ndarray:
    """Daily-close path simulation: exit at first close beyond stop/target else last close. paths: n x H."""
    out = paths[:, -1].copy()
    hit = np.zeros(len(paths), bool)
    for k in range(paths.shape[1]):
        p = paths[:, k]
        ex = ~hit & ((p <= -stop) | (p >= target))
        out[ex] = p[ex]
        hit |= ex
    return out - cost


def main() -> dict:
    close, bench, mem = load_close()
    feats = build_features(close, bench)
    out = build_outcomes(close)
    T, N = close.shape
    long = {k: feats[k].values.reshape(-1) for k in FEATURES}
    long["ret"] = out["ret"].values.reshape(-1)
    long["mae"] = out["mae"].values.reshape(-1)
    long["mfe"] = out["mfe"].values.reshape(-1)
    long["member"] = mem.values.reshape(-1)
    pth = out["path"].transpose(1, 2, 0).reshape(T * N, H)
    dates = np.repeat(close.index.values, N)
    syms = np.tile(close.columns.values, T)
    df = pd.DataFrame(long)
    df["date"], df["sym"] = dates, syms
    ok = df.member & df[FEATURES + ["ret", "mae", "mfe"]].notna().all(axis=1)
    df, pth = df[ok].reset_index(drop=True), pth[ok.values]
    print("rows", len(df), "dates", df.date.nunique())

    # walk-forward by quarter; test every 5th trading day; train strictly before quarter start minus purge
    tdays = pd.DatetimeIndex(sorted(df.date.unique()))
    qs = pd.date_range("2019-01-01", "2026-12-01", freq="QS")
    preds = []
    for q0 in qs:
        q1 = q0 + pd.DateOffset(months=3)
        train = df.date < (q0 - pd.Timedelta(days=int(H) + 5))
        if train.sum() < 50_000:
            continue
        test_days = tdays[(tdays >= q0) & (tdays < q1)][::5]
        te = df.date.isin(test_days)
        if not te.any():
            continue
        eng = AnalogEngine().fit(df.loc[train, FEATURES].values, df.loc[train, "ret"].values,
                                 df.loc[train, "mae"].values, df.loc[train, "mfe"].values)
        p = eng.predict(df.loc[te, FEATURES].values)
        p.index = df.index[te]
        preds.append(p)
        print(q0.date(), "train", int(train.sum()), "test", int(te.sum()), flush=True)
    P = pd.concat(preds)
    R = df.loc[P.index].join(P)
    R["pidx"] = P.index
    R["rank_mom"] = R["r120"]
    R["hold"] = R.date >= HOLDOUT
    ev = {}
    for name, sub in (("all", R), ("holdout_2023+", R[R.hold]), ("pre_2023", R[~R.hold])):
        ic = spearman_by_date(sub, "mean", "ret")
        ic_mom = spearman_by_date(sub, "rs60", "ret")
        ic_dist = spearman_by_date(sub, "dist200", "ret")
        g = sub.groupby("date")
        top = g.apply(lambda x: x.nlargest(max(5, len(x) // 10), "mean")["ret"].mean())
        allm = g["ret"].mean()
        bot = g.apply(lambda x: x.nsmallest(max(5, len(x) // 10), "mean")["ret"].mean())
        rng = np.random.default_rng(0)
        rnd = g.apply(lambda x: x.sample(max(5, len(x) // 10), random_state=int(rng.integers(1e9)))["ret"].mean())
        n = len(top)
        ev[name] = {"n_dates": n, "IC_analog": round(float(ic.mean()), 4), "IC_t": round(float(ic.mean() / ic.std() * np.sqrt(len(ic))), 2),
                    "IC_rs60": round(float(ic_mom.mean()), 4), "IC_dist200": round(float(ic_dist.mean()), 4),
                    "top_decile_net_ret_%": round(float(top.mean() * 100), 3), "all_members_%": round(float(allm.mean() * 100), 3),
                    "random_decile_%": round(float(rnd.mean() * 100), 3), "bottom_decile_%": round(float(bot.mean() * 100), 3),
                    "top_minus_all_t": round(float((top - allm).mean() / (top - allm).std() * np.sqrt(n)), 2),
                    "top_winrate": round(float((top > 0).mean()), 3)}
    # calibration of P(win)
    R["pwin_bin"] = pd.qcut(R["pwin"], 5, duplicates="drop")
    calib = R.groupby("pwin_bin", observed=True).apply(lambda x: {"pred": round(x.pwin.mean(), 3), "real": round((x.ret > 0).mean(), 3), "n": len(x)}).tolist()
    # dynamic vs fixed exits on top-decile picks
    sel = R.groupby("date", group_keys=False).apply(lambda x: x.nlargest(max(5, len(x) // 10), "mean"))
    paths = pth[df.index.get_indexer(sel["pidx"])]
    exits = {}
    for nm, (st, tg) in {"hold_10d": (np.full(len(sel), 9.9), np.full(len(sel), 9.9)),
                         "fixed_-5/+8": (np.full(len(sel), .05), np.full(len(sel), .08)),
                         "fixed_-3/+6": (np.full(len(sel), .03), np.full(len(sel), .06)),
                         "analog_stop=MAEq20,target=MFEq50": (np.clip(-sel.mae_q20.values, .01, .15), np.clip(sel.mfe_q50.values, .01, .3))}.items():
        r = simulate(paths, st, tg, 0.004)
        for part, mask in (("all", np.ones(len(sel), bool)), ("holdout", (sel.date >= HOLDOUT).values)):
            exits[f"{nm} [{part}]"] = {"mean_net_%": round(float(r[mask].mean() * 100), 3), "win": round(float((r[mask] > 0).mean()), 3), "n": int(mask.sum())}
    rep = {"horizon_days": H, "cost_rt": 0.004, "universe": "PIT Nifty100 (ex-members w/o prices missing)", "walk_forward": "quarterly refit, 5-day test spacing, purge H+5d",
           "eval": ev, "calibration_pwin": calib, "exit_comparison_top_decile": exits,
           "caveats": "close-only paths; overlapping 10d outcomes (t-stats overstated); survivorship partly remains (delisted losers missing)"}
    (ROOT / "models" / "analog_backtest.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
