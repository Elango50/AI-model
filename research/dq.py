"""Daily-bar data-quality checks. A symbol that fails is excluded from suggestions (bad data -> bad signal)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def check_symbol(df: pd.DataFrame, asof: pd.Timestamp) -> list[str]:
    """Return a list of problems ('' list = clean)."""
    bad: list[str] = []
    if len(df) < 300:
        return [f"only {len(df)} bars"]
    lag = int(np.busday_count(df.index[-1].date(), asof.date()))
    if lag > 3:
        bad.append(f"stale: last bar {df.index[-1].date()} ({lag} sessions behind)")
    tail = df.tail(250)
    if (tail[["open", "high", "low", "close"]] <= 0).any().any() or tail[["open", "high", "low", "close"]].isna().any().any():
        bad.append("non-positive/NaN prices")
    if (tail["high"] < tail[["open", "close", "low"]].max(axis=1) - 1e-9).any():
        bad.append("high below open/close/low (corrupt bar)")
    jump = tail["close"].pct_change().abs()
    if (jump > 0.25).any():
        d = jump.idxmax()
        bad.append(f"{jump.max()*100:.0f}% one-day move on {d.date()} (unadjusted split/bonus?)")
    if (df["volume"].tail(20) == 0).sum() >= 3:
        bad.append("zero volume on >=3 of last 20 days")
    gaps = np.busday_count(df.index[-250:-1].values.astype("datetime64[D]"), df.index[-249:].values.astype("datetime64[D]"))
    if (gaps > 7).any():
        bad.append("calendar gap > 7 business days in last year")
    return bad


def check_all(data: dict[str, pd.DataFrame], skip: set[str]) -> dict:
    asof = max(d.index[-1] for k, d in data.items() if k not in skip)
    issues = {k: p for k, d in data.items() if k not in skip and (p := check_symbol(d, asof))}
    n = len([k for k in data if k not in skip])
    return {"asof": str(asof.date()), "checked": n, "failed": len(issues), "issues": issues,
            "exclude": sorted(k for k, p in issues.items() if any(x.startswith(("stale", "non-positive", "high below", "only")) or "unadjusted" in x for x in p))}
