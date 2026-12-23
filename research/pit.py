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
    cols.update(_bhav_fill(iv, cols))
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


def _bhav_fill(iv: pd.DataFrame, have: dict) -> dict:
    """Prices for ever-members that Yahoo no longer serves, from NSE bhavcopy (feeds/nse_bhavcopy.py). Unadjusted close;
    the last price is treated as the exit for merged/delisted names (merger consideration is NOT modelled)."""
    f = PIT / "bhav_extra.csv"
    if not f.exists():
        return {}
    b = pd.read_csv(f, parse_dates=["d"])
    mp = dict(zip(iv.symbol_at_entry, iv.current_symbol))
    rn = PIT / "symbol_renames.csv"
    if rn.exists():
        r = pd.read_csv(rn)
        for o, n in zip(r.old_symbol, r.new_symbol):
            mp.setdefault(o, mp.get(n, n))
    missing = set(iv.current_symbol) - set(have)
    b["cur"] = b["symbol"].map(lambda x: mp.get(x, x))
    b = b[b["cur"].isin(missing)]
    out = {}
    for cur, g in b.groupby("cur"):
        g = g.sort_values("d").drop_duplicates("d", keep="last")
        if len(g) >= 100:
            out[cur] = _neutralise_corp_actions(g.set_index("d")["close"], cur)
    return out


ADJUSTMENTS: list[tuple[str, str, float]] = []   # (symbol, date, ratio) logged for the report


def _neutralise_corp_actions(s: pd.Series, name: str, thr: float = 0.6) -> pd.Series:
    """Unadjusted NSE closes: a one-day close ratio below `thr` is treated as a bonus/split/demerger (value-neutral) and the
    history before it is scaled so that day's return is 0. Real crashes above -40% are untouched; a genuine >40% one-day
    crash would be neutralised too (rare for Nifty 100 members; the events are logged in ADJUSTMENTS)."""
    s = s.copy()
    r = s / s.shift(1)
    for d in r[r < thr].index[::-1]:
        ratio = float(r[d])
        s[s.index < d] *= ratio
        ADJUSTMENTS.append((name, str(d.date()), round(ratio, 3)))
    return s
