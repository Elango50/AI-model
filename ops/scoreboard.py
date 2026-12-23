"""Forward scoreboard: resolved suggestions vs baselines, with a pre-registered success bar (frozen here).

Bar to call the suggestion engine useful: >= MIN_N resolved triggered suggestions AND mean net return per trade beats the
equal-weight universe over the same dates/horizon by paired t >= 2 AND beats the 95th percentile of random same-size picks.
Until then the status is COLLECTING or NOT_BETTER; nothing here unlocks live trading by itself."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.costs import CostModel
from .store import Store

MIN_N = 100
MAXHOLD = 10
T_BAR = 2.0


def _universe_return(data: dict[str, pd.DataFrame], asof: pd.Timestamp, cost_frac: float) -> list[float]:
    out = []
    for sym, df in data.items():
        idx = df.index.get_indexer([asof])
        if idx[0] < 0:
            continue
        i = int(idx[0])
        if i + MAXHOLD >= len(df):
            continue
        o = float(df["open"].iloc[i + 1])
        c = float(df["close"].iloc[i + MAXHOLD])
        if o > 0:
            out.append(c / o - 1 - cost_frac)
    return out


def compute(store: Store, data: dict[str, pd.DataFrame], seed: int = 0, n_random: int = 500) -> dict:
    rows = store.query("SELECT asof, symbol, entry, stop, net_r FROM suggestion_log "
                       "WHERE resolved=1 AND state='BREAKOUT_TRIGGERED' AND outcome NOT IN ('NO_FILL_GAP','BAD_RISK') AND net_r IS NOT NULL")
    total_logged = store.query("SELECT COUNT(*) n FROM suggestion_log")[0]["n"]
    out = {"logged": total_logged, "resolved_triggered": len(rows), "min_n": MIN_N, "bar": f"n>={MIN_N}, paired t>={T_BAR} vs equal-weight, > random p95"}
    if len(rows) < 5:
        out["status"] = f"COLLECTING {len(rows)}/{MIN_N}"
        return out
    cost = CostModel.cnc().total_fraction()
    market = {k: v for k, v in data.items() if k != "NIFTY50"}
    rng = np.random.default_rng(seed)
    mine, ew, rand_means = [], [], []
    pools = {}
    for r in rows:
        pct = r["net_r"] * (r["entry"] - r["stop"]) / r["entry"]
        if r["asof"] not in pools:
            pools[r["asof"]] = _universe_return(market, pd.Timestamp(r["asof"]), cost)
        pool = pools[r["asof"]]
        if len(pool) < 10:
            continue
        mine.append(pct)
        ew.append(float(np.mean(pool)))
    if len(mine) < 5:
        out["status"] = f"COLLECTING {len(mine)}/{MIN_N}"
        return out
    mine, ew = np.array(mine), np.array(ew)
    pool_list = [pools[r["asof"]] for r in rows if len(pools[r["asof"]]) >= 10]
    for _ in range(n_random):
        rand_means.append(float(np.mean([rng.choice(p) for p in pool_list])))
    diff = mine - ew
    t = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))) if len(diff) > 2 and diff.std() > 0 else 0.0
    p95 = float(np.quantile(rand_means, 0.95))
    out.update({"n": len(mine), "mean_net_pct": round(float(mine.mean() * 100), 3), "equal_weight_pct": round(float(ew.mean() * 100), 3),
                "random_p95_pct": round(p95 * 100, 3), "paired_t_vs_ew": round(t, 2), "win_rate": round(float((mine > 0).mean()), 3)})
    if len(mine) < MIN_N:
        out["status"] = f"COLLECTING {len(mine)}/{MIN_N}"
    elif t >= T_BAR and mine.mean() > p95:
        out["status"] = "BEATS_BASELINES"
    else:
        out["status"] = "NOT_BETTER_THAN_BASELINES"
    return out
