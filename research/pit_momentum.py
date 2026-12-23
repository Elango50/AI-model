"""Survivorship-reduced momentum test: only stocks that were NIFTY-100 members on each rebalance date are eligible.

Membership: data/pit/NIFTY100_intervals.csv (independent reconstruction of NSE index changes, MIT,
github.com/marketcalls/india-index-pit-universe).  Prices: research.duckdb + Yahoo for former members
(data/pit/extra_prices.csv.gz).  Former members that Yahoo no longer serves (merged/delisted) are MISSING, which still
biases results upward - the report states the covered fraction of member-slots per year."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import equity_stats
from .costs import CostModel
from .data import BENCH_NAME, load_daily

ROOT = Path(__file__).resolve().parents[1]
PIT = ROOT / "data" / "pit"
K, CUTOFF = 10, pd.Timestamp("2023-01-01")


def fetch_extra() -> list[str]:
    import yfinance as yf
    iv = pd.read_csv(PIT / "NIFTY100_intervals.csv")
    from . import data as _d  # noqa: F401
    have = set(load_daily(sorted(set(iv.current_symbol))).keys())
    miss = sorted(set(iv.current_symbol) - have)
    df = yf.download([m + ".NS" for m in miss], start="2015-06-01", end="2026-12-24", auto_adjust=True,
                     progress=False, group_by="ticker", threads=True)
    rows = []
    for m in miss:
        try:
            d = df[m + ".NS"].dropna(subset=["Close"])
        except Exception:
            continue
        if len(d) >= 100:
            d = d.reset_index().rename(columns={"Date": "d", "Close": "close"})
            d["symbol"] = m
            rows.append(d[["symbol", "d", "close"]])
    pd.concat(rows).to_csv(PIT / "extra_prices.csv.gz", index=False)
    return [r["symbol"].iloc[0] for r in rows]


def _members(iv: pd.DataFrame, day: pd.Timestamp) -> set[str]:
    m = iv[(pd.to_datetime(iv.start) <= day) & (iv.end.isna() | (pd.to_datetime(iv.end) >= day))]
    return set(m.current_symbol)


def main() -> dict:
    iv = pd.read_csv(PIT / "NIFTY100_intervals.csv")
    names = sorted(set(iv.current_symbol))
    data = load_daily(names)
    bench = data[BENCH_NAME]["close"]
    cols = {s: d["close"] for s, d in data.items() if s in set(names)}
    ex = pd.read_csv(PIT / "extra_prices.csv.gz", parse_dates=["d"])
    for s, g in ex.groupby("symbol"):
        if s not in cols:
            cols[s] = g.set_index("d")["close"]
    close = pd.concat(cols, axis=1).sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    bench.index = pd.to_datetime(bench.index).tz_localize(None).normalize()
    close = close[close.index >= pd.Timestamp("2016-06-01")].ffill(limit=3)
    rets = close.pct_change().fillna(0.0)
    mom = close.shift(21) / close.shift(252) - 1
    one_way = CostModel.cnc(notional=50_000.0).total_fraction() / 2
    rb = close.groupby([close.index.year, close.index.month]).tail(1).index

    cur_set: set = set()

    def run(pit: bool, rank: bool, seed=0):
        rng = np.random.default_rng(seed)
        w = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        for d in rb:
            i = close.index.get_loc(d)
            if i + 1 >= len(close) or d < pd.Timestamp("2017-06-01"):
                continue
            elig = close.columns[close.iloc[i].notna() & mom.iloc[i].notna()]
            if pit:
                mem = _members(iv, d)
                elig = [c for c in elig if c in mem]
            else:
                elig = [c for c in elig if c in cur_set]
            if len(elig) < K:
                continue
            m = mom.iloc[i][elig]
            pick = m.nlargest(K).index if rank else rng.choice(elig, K, replace=False)
            new = pd.Series(0.0, index=close.columns); new[list(pick)] = 1.0 / K
            w.iloc[i + 1:] = new.values
        w = w.shift(1).fillna(0.0)
        return (w * rets).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0.0) * one_way

    cur_set.update(c for c in close.columns if c in set(load_daily(names).keys()) and iv[(iv.current_symbol == c) & iv.end.isna()].shape[0] > 0)
    out = {}
    runs = {"momentum top10, POINT-IN-TIME members": run(True, True),
            "momentum top10, today's members only (survivor-biased)": run(False, True),
            "random 10 of PIT members": pd.concat([run(True, False, s) for s in range(8)], axis=1).mean(axis=1)}
    # equal-weight of PIT members (monthly)
    ew = pd.Series(0.0, index=close.index)
    wm = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for d in rb:
        i = close.index.get_loc(d)
        if i + 1 >= len(close):
            continue
        mem = _members(iv, d)
        el = [c for c in close.columns[close.iloc[i].notna()] if c in mem]
        if el:
            new = pd.Series(0.0, index=close.columns); new[el] = 1.0 / len(el); wm.iloc[i + 1:] = new.values
    wm = wm.shift(1).fillna(0.0)
    runs["equal-weight PIT members"] = (wm * rets).sum(axis=1) - wm.diff().abs().sum(axis=1).fillna(0.0) * one_way
    runs["NIFTY buy&hold"] = bench.pct_change().fillna(0.0).reindex(close.index).fillna(0.0)
    start = pd.Timestamp("2018-01-01")
    for n, s in runs.items():
        f, ho = s[s.index >= start], s[s.index >= CUTOFF]
        out[n] = {"since_2018": equity_stats(f), "holdout_2023+": equity_stats(ho),
                  "by_year_pct": {int(y): round(float((1 + g).prod() - 1) * 100, 1) for y, g in f.groupby(f.index.year)}}
    cov = {}
    for y in range(2018, 2027):
        d = pd.Timestamp(f"{y}-06-30")
        mem = _members(iv, d)
        cov[y] = f"{len([m for m in mem if m in close.columns and close[m].loc[:d].notna().any()])}/{len(mem)} members priced"
    out["price_coverage_of_members"] = cov
    (ROOT / "models" / "pit_momentum_report.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys
    if "--fetch" in sys.argv:
        print("fetched:", fetch_extra())
    r = main()
    for n, v in r.items():
        if n == "price_coverage_of_members":
            print("\ncoverage:", v); continue
        print(f"\n{n}")
        for k in ("since_2018", "holdout_2023+"):
            e = v[k]; print(f"  {k:14s} CAGR {e['cagr']*100:5.1f}%  Sharpe {e['sharpe']:.2f}  maxDD {e['max_dd']*100:6.1f}%")
        print("  by year %:", v["by_year_pct"])
