"""Learning-loop evidence: log every suggestion, resolve outcomes from later bars, compute live model health + drift."""
from __future__ import annotations

from datetime import datetime

from core import clock
from typing import Any

import numpy as np
import pandas as pd

from research.costs import CostModel
from .store import Store

FAIL_DAYS = 3
MIN_LIVE_N = 30


def log_suggestions(store: Store, out: dict, model_version: str) -> int:
    n = 0
    for c in list(out.get("suggestions", [])) + list(out.get("avoid", [])):
        p = c["plan"]
        cur = store.execute(
            "INSERT OR IGNORE INTO suggestion_log(asof,symbol,decision,state,p_false,level,entry,stop,target,model_version,created)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [out["data_asof"], c["symbol"], c["decision"], c["state"], c.get("p_false_breakout"), c["breakout_level"],
             p["entry_limit"], p["stop_loss"], p["target"], model_version, clock.stamp()])
        n += cur.rowcount
        store.append_advice(out["data_asof"], c["symbol"], c["decision"], {"card": c, "model_version": model_version, "regime": out.get("regime"),
                                                                          "validation": out.get("validation", {}).get("status"), "capital": out.get("capital")})
    return n


def _bracket(df: pd.DataFrame, i: int, entry_limit: float, stop: float, target: float, maxhold: int, cost: CostModel):
    """Replay a next-open limit entry then fixed stop/target (stop-first, gap-aware). Returns (outcome, net_r) or None."""
    n = len(df)
    if i + 1 >= n:
        return None
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    if o[i + 1] > entry_limit:
        return "NO_FILL_GAP", 0.0
    entry = o[i + 1] * (1 + cost.slip())
    risk = entry - stop
    if risk <= 0:
        return "BAD_RISK", 0.0
    last = min(i + maxhold, n - 1)
    px, why = c[last], "TIME"
    for j in range(i + 1, last + 1):
        if j > i + 1 and o[j] <= stop:
            px, why = o[j], "GAP_STOP"; break
        if l[j] <= stop:
            px, why = stop, "STOP"; break
        if h[j] >= target:
            px, why = target, "TARGET"; break
    net = px * (1 - cost.slip()) / entry - 1 - cost.fee_fraction()
    return why, float(net / (risk / entry))


def resolve(store: Store, data: dict[str, pd.DataFrame], maxhold: int = 10) -> int:
    rows = store.query("SELECT * FROM suggestion_log WHERE resolved = 0")
    cost, done = CostModel.cnc(), 0
    for r in rows:
        df = data.get(r["symbol"])
        if df is None:
            continue
        idx = df.index.get_indexer([pd.Timestamp(r["asof"])])
        if idx[0] < 0:
            continue
        i = int(idx[0])
        later = len(df) - 1 - i
        if later < FAIL_DAYS:
            continue
        false = int((df["close"].to_numpy(float)[i + 1 : i + 1 + FAIL_DAYS] < r["level"]).any())
        if later < maxhold:
            store.execute("UPDATE suggestion_log SET false_bo=? WHERE id=?", [false, r["id"]])
            continue
        res = _bracket(df, i, r["entry"], r["stop"], r["target"], maxhold, cost) if r["state"] == "BREAKOUT_TRIGGERED" else ("NOT_TRIGGERED", 0.0)
        store.execute("UPDATE suggestion_log SET false_bo=?, outcome=?, net_r=?, resolved=1 WHERE id=?",
                      [false if r["state"] == "BREAKOUT_TRIGGERED" else None, res[0], res[1], r["id"]])
        done += 1
    return done


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import rankdata
    y = y.astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def model_health(store: Store, cutoff: float, data_asof: str | None = None, today: datetime | None = None) -> dict[str, Any]:
    """OK | INSUFFICIENT_DATA | DEGRADED | STALE. DEGRADED blocks auto-entry and live routing."""
    today = today or clock.now_ist_naive()
    h: dict[str, Any] = {"status": "INSUFFICIENT_DATA", "checked": today.isoformat(timespec="seconds")}
    if data_asof and (today - datetime.fromisoformat(data_asof)).days > 5:
        h.update(status="STALE", detail=f"price data as of {data_asof} is more than 5 days old")
        return h
    rows = store.query("SELECT p_false, false_bo FROM suggestion_log WHERE p_false IS NOT NULL AND false_bo IS NOT NULL")
    h["live_scored_n"] = len(rows)
    if len(rows) < MIN_LIVE_N:
        h["detail"] = f"{len(rows)}/{MIN_LIVE_N} live-scored breakouts resolved; model trusted on backtest evidence only"
        return h
    y = np.array([r["false_bo"] for r in rows], float)
    p = np.array([r["p_false"] for r in rows], float)
    auc = _auc(y, p)
    acc, rej = y[p <= cutoff], y[p > cutoff]
    h.update(live_auc=round(auc, 3), accepted_false_rate=round(float(acc.mean()), 3) if len(acc) else None,
             rejected_false_rate=round(float(rej.mean()), 3) if len(rej) else None)
    bad = auc < 0.50 or (len(acc) >= 10 and len(rej) >= 10 and acc.mean() >= rej.mean())
    h["status"] = "DEGRADED" if bad else "OK"
    h["detail"] = "live ranking no better than chance: DEGRADED, auto-entry and live routing blocked" if bad else "live evidence consistent with backtest"
    return h


def psi(base: pd.Series, live: pd.Series, bins: int = 10) -> float:
    base, live = base.dropna(), live.dropna()
    if len(base) < 50 or len(live) < 20:
        return float("nan")
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.histogram(base, edges)[0] / len(base)
    l = np.histogram(live, edges)[0] / len(live)
    b, l = np.clip(b, 1e-4, None), np.clip(l, 1e-4, None)
    return float(np.sum((l - b) * np.log(l / b)))


def feature_drift(ev: pd.DataFrame, features: list[str], asof: pd.Timestamp, months: int = 6) -> dict[str, Any]:
    cut = asof - pd.DateOffset(months=months)
    base, live = ev[ev["signal_date"] < cut], ev[ev["signal_date"] >= cut]
    vals = {f: psi(base[f], live[f]) for f in features}
    vals = {k: round(v, 3) for k, v in vals.items() if np.isfinite(v)}
    worst = sorted(vals.items(), key=lambda kv: -kv[1])[:3]
    return {"worst": worst, "max_psi": worst[0][1] if worst else None,
            "status": "DRIFT" if worst and worst[0][1] > 0.25 else "OK", "live_events": int(len(live))}
