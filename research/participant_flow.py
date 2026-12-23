"""Pre-registered test: does FII index-futures positioning predict NIFTY forward returns? (4 variants, all reported)

Signal (known after the close of day t, from NSE's participant OI file): FII net index-futures ratio
  level  = (long - short) / (long + short);  change = level_t - level_{t-5}
Target: NIFTY return from close t+1 to close t+1+h (one-day lag), h in {5, 20}.
Statistics: Spearman IC on NON-overlapping samples (every h days) with expanding-window (no look-ahead) tercile spread;
reported all-sample and 2023+ hold-out; costs are not applied (this is an information test, not a strategy)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import trials
from .data import BENCH_NAME, load_daily

ROOT = Path(__file__).resolve().parents[1]
HOLD = pd.Timestamp("2023-01-01")


def load_signal() -> pd.DataFrame:
    p = pd.read_csv(ROOT / "data" / "pit" / "participant_oi.csv", parse_dates=["d"])
    f = p[p.participant == "FII"].set_index("d").sort_index()
    f = f[~f.index.duplicated()]
    level = (f.fut_idx_long - f.fut_idx_short) / (f.fut_idx_long + f.fut_idx_short)
    return pd.DataFrame({"level": level, "change": level - level.shift(5)})


def main() -> dict:
    sig = load_signal()
    px = load_daily([])[BENCH_NAME]["close"]
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    res = {"signal_days": len(sig), "first": str(sig.index.min().date()), "last": str(sig.index.max().date())}
    for h in (5, 20):
        fwd = px.shift(-(1 + h)) / px.shift(-1) - 1
        df = sig.join(fwd.rename("fwd"), how="inner").dropna()
        for name in ("level", "change"):
            s = df.iloc[::h]                            # non-overlapping
            x = s[name]
            ic = float(x.corr(s["fwd"], method="spearman"))
            n = len(s)
            t = ic * np.sqrt((n - 2) / max(1e-9, 1 - ic ** 2))
            # expanding-window terciles: classify each day vs history only
            lo = x.expanding(min_periods=60).quantile(1 / 3).shift(1)
            hi = x.expanding(min_periods=60).quantile(2 / 3).shift(1)
            top, bot = s[x > hi]["fwd"], s[x < lo]["fwd"]
            def blk(mask):
                ss = s[mask]
                xx = ss[name]
                return {"n": len(ss), "IC": round(float(xx.corr(ss["fwd"], method="spearman")), 3) if len(ss) > 20 else None}
            res[f"{name}_h{h}"] = {
                "n": n, "IC": round(ic, 3), "t": round(float(t), 2),
                "top_tercile_mean_%": round(float(top.mean() * 100), 2), "bottom_tercile_mean_%": round(float(bot.mean() * 100), 2),
                "all_mean_%": round(float(s["fwd"].mean() * 100), 2), "n_top": len(top), "n_bot": len(bot),
                "holdout_2023+": blk(s.index >= HOLD), "pre_2023": blk(s.index < HOLD)}
    trials.register("participant_flow", 4)
    (ROOT / "models" / "participant_flow_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
