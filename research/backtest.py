"""Event-driven daily backtester: next-open entries, intrabar stop/target (stop-first), gap-aware, cost-aware."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import CostModel


def simulate_symbol(
    symbol: str, f: pd.DataFrame, entry: np.ndarray, exit_sig: np.ndarray | None, *,
    stop_atr: float, rr: float | None, maxhold: int, cost: CostModel,
    level: np.ndarray | None = None, buf_atr: float = 0.5, max_risk_atr: float | None = None,
    fail_days: int = 0, be_r: float = 0.0, trail_atr: float = 0.0,
) -> list[dict]:
    """level: per-signal breakout level -> structure stop (level - buf_atr*ATR), failed-breakout exit if a close
    falls back below level within fail_days, break-even once +be_r, then chandelier trail (run high - trail_atr*ATR)."""
    o, h, l, c = (f[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = f["atr14"].to_numpy(float)
    idx = f.index
    n = len(f)
    slip, fee = cost.slip(), cost.fee_fraction()
    trades: list[dict] = []
    free_at = 0
    for i in np.flatnonzero(entry):
        if i < free_at or i + 1 >= n or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        e_raw = o[i + 1]
        if level is not None and np.isfinite(level[i]):
            stop = level[i] - buf_atr * atr[i]
        else:
            stop = e_raw - stop_atr * atr[i]
        if stop <= 0 or stop >= e_raw:
            continue
        if max_risk_atr is not None and (e_raw - stop) > max_risk_atr * atr[i]:
            continue  # anti-chase: too far above the structure to risk sensibly
        entry_px = e_raw * (1 + slip)
        stop_pct = (entry_px - stop) / entry_px
        if not (0.005 <= stop_pct <= 0.25):
            continue
        target = e_raw + rr * (e_raw - stop) if rr else np.inf
        last = min(i + maxhold, n - 1)
        exit_px, reason, j_exit = c[last], "TIME", last
        stop0, stop_cur, run_hi = stop, stop, e_raw
        for j in range(i + 1, last + 1):
            if j > i + 1 and o[j] <= stop_cur:
                exit_px, reason, j_exit = o[j], "GAP_STOP", j
                break
            if l[j] <= stop_cur:
                exit_px, reason, j_exit = stop_cur, ("STOP" if stop_cur <= stop0 else "TRAIL"), j
                break
            if h[j] >= target:
                exit_px, reason, j_exit = target, "TARGET", j
                break
            if level is not None and fail_days and (j - i) <= fail_days and c[j] < level[i]:
                exit_px, reason, j_exit = c[j], "FAILED_BO", j
                break
            if exit_sig is not None and exit_sig[j]:
                exit_px, reason, j_exit = c[j], "SIGNAL", j
                break
            run_hi = max(run_hi, h[j])
            r_unit = e_raw - stop0
            if be_r and run_hi >= e_raw + be_r * r_unit:
                stop_cur = max(stop_cur, e_raw)
                if trail_atr:
                    stop_cur = max(stop_cur, run_hi - trail_atr * atr[i])
        exit_net = exit_px * (1 - slip)
        gross = exit_net / entry_px - 1.0
        net = gross - fee
        # daily MTM path (cost charged on exit day) for portfolio equity curve
        px = np.concatenate(([entry_px], c[i + 1 : j_exit]))
        closes = np.concatenate((c[i + 1 : j_exit], [exit_net]))
        path = closes / px - 1.0
        path[-1] -= fee
        trades.append(
            {
                "symbol": symbol, "entry_date": idx[i + 1], "exit_date": idx[j_exit], "signal_date": idx[i],
                "entry": entry_px, "exit": exit_net, "stop_pct": stop_pct, "net_ret": net,
                "r": net / stop_pct, "hold": j_exit - i, "reason": reason,
                "path_idx": (i + 1, j_exit), "path": path,
            }
        )
        free_at = j_exit
    return trades


def portfolio_series(trades: pd.DataFrame, calendar: pd.DatetimeIndex, *, max_pos: int = 10,
                     risk: float = 0.005, wcap: float = 0.15, seed: int = 7) -> tuple[pd.Series, pd.DataFrame]:
    """Allocate capital to trades (risk-per-trade sizing, concurrency cap) and return daily portfolio returns."""
    if trades.empty:
        return pd.Series(0.0, index=calendar), trades
    t = trades.copy()
    rng = np.random.default_rng(seed)
    t["_tie"] = rng.random(len(t))
    t = t.sort_values(["entry_date", "_tie"]).reset_index(drop=True)
    cal_pos = {d: k for k, d in enumerate(calendar)}
    open_exits: list[pd.Timestamp] = []
    keep = []
    for k, row in t.iterrows():
        open_exits = [x for x in open_exits if x >= row["entry_date"]]
        if len(open_exits) >= max_pos:
            continue
        open_exits.append(row["exit_date"])
        keep.append(k)
    t = t.loc[keep].copy()
    t["weight"] = np.minimum(risk / t["stop_pct"], wcap)
    daily = np.zeros(len(calendar))
    for _, row in t.iterrows():
        start = cal_pos.get(row["entry_date"])
        if start is None:
            continue
        p = row["path"]
        end = min(start + len(p), len(calendar))
        daily[start:end] += row["weight"] * p[: end - start]
    return pd.Series(daily, index=calendar), t


def equity_stats(daily: pd.Series) -> dict:
    d = daily.astype(float)
    eq = (1 + d).cumprod()
    dd = (eq / eq.cummax() - 1).min() if len(eq) else 0.0
    yrs = max(len(d) / 252.0, 1e-9)
    sd = d.std(ddof=1)
    sharpe = float(d.mean() / sd * np.sqrt(252)) if sd and sd > 0 else 0.0
    return {"cagr": float(eq.iloc[-1] ** (1 / yrs) - 1) if len(eq) else 0.0, "sharpe": sharpe,
            "max_dd": float(dd), "total_ret": float(eq.iloc[-1] - 1) if len(eq) else 0.0}


def trade_stats(t: pd.DataFrame, extra_cost: float = 0.0) -> dict:
    if t.empty:
        return {"trades": 0, "win_rate": 0.0, "exp_r": 0.0, "pf": 0.0, "avg_ret_pct": 0.0, "avg_hold": 0.0}
    net = t["net_ret"] - extra_cost
    r = net / t["stop_pct"]
    gp, gl = net[net > 0].sum(), -net[net < 0].sum()
    return {"trades": int(len(t)), "win_rate": float((net > 0).mean() * 100), "exp_r": float(r.mean()),
            "pf": float(gp / gl) if gl > 0 else float("inf"), "avg_ret_pct": float(net.mean() * 100),
            "avg_hold": float(t["hold"].mean())}
