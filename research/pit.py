"""Point-in-time Nifty 100 close-price panel + membership mask (shared by research scripts)."""
from __future__ import annotations

import pandas as pd

from .data import BENCH_NAME, load_daily
from .pit_momentum import PIT, _members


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
