"""Split/bonus handling for the 5-minute store, which is NOT split-adjusted (the daily store is)."""
from __future__ import annotations

import pandas as pd

SPLIT_RATIOS = (2.0, 3.0, 4.0, 5.0, 10.0, 20.0)


def split_factor(prev_close: float | None, next_open: float | None) -> float:
    """Forward split/bonus detector between two sessions. The 5-minute store is not split-adjusted, so a 4:1 split
    makes the old session look 4x pricier. Only clean, common ratios are treated as splits (never a plain gap)."""
    if not prev_close or not next_open or next_open <= 0:
        return 1.0
    r = prev_close / next_open
    for k in SPLIT_RATIOS:
        if abs(r / k - 1) < 0.12:
            return k
    return 1.0


def adjust_splits(df: pd.DataFrame, known: dict[str, float] | None = None) -> pd.DataFrame:
    """Back-adjust earlier sessions for any detected split so the series is continuous."""
    if df.empty or df["trade_date"].nunique() < 2:
        return df
    d = df.copy()
    days = list(d["trade_date"].drop_duplicates())
    factor, adj = 1.0, {}
    for i in range(len(days) - 1, 0, -1):
        prev, cur = d[d["trade_date"] == days[i - 1]], d[d["trade_date"] == days[i]]
        day_key = str(pd.Timestamp(days[i]).date())
        if known and day_key in known:               # authoritative ratio (corporate-action feed) beats price detection
            f = float(known[day_key])
        else:
            f = split_factor(float(prev["close"].iloc[-1]), float(cur["open"].iloc[0]))
        factor *= f
        if factor != 1.0:
            adj[days[i - 1]] = factor
    for day, f in adj.items():
        m = d["trade_date"] == day
        d.loc[m, ["open", "high", "low", "close"]] = d.loc[m, ["open", "high", "low", "close"]] / f
        d.loc[m, "volume"] = d.loc[m, "volume"] * f
    return d
