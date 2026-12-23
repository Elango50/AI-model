"""Fact tools for the analyst. Every number the analyst may state must come from one of these functions."""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pandas as pd

from analog.engine import FEATURES, H, AnalogEngine, build_features, build_outcomes

_lock = threading.Lock()
_panel: dict[str, Any] = {}


def _build_panel() -> dict[str, Any]:
    from research.pit import load_close
    close, bench, mem = load_close()
    feats = build_features(close, bench)
    out = build_outcomes(close)
    T, N = close.shape
    X = np.stack([feats[k].values.reshape(-1) for k in FEATURES], axis=1)
    ret, mae, mfe = (out[k].values.reshape(-1) for k in ("ret", "mae", "mfe"))
    ok = mem.values.reshape(-1) & np.isfinite(X).all(1) & np.isfinite(ret) & np.isfinite(mae) & np.isfinite(mfe)
    eng = AnalogEngine().fit(X[ok], ret[ok], mae[ok], mfe[ok])
    rm = out["ret"].where(mem)
    recent = rm[rm.index >= rm.index[-1] - pd.DateOffset(years=3)].stack().dropna()
    base = {"n": int(len(recent)), "mean_pct": float(recent.mean() * 100), "win_rate": float((recent > 0).mean()),
            "q10_pct": float(recent.quantile(.1) * 100), "q50_pct": float(recent.quantile(.5) * 100), "q90_pct": float(recent.quantile(.9) * 100)}
    return {"close": close, "feats": feats, "engine": eng, "base": base, "asof": close.index[-1]}


def panel() -> dict[str, Any]:
    with _lock:
        if not _panel:
            _panel.update(_build_panel())
        return _panel


def reset_panel() -> None:
    with _lock:
        _panel.clear()


def base_rates() -> dict[str, float]:
    b = panel()["base"]
    return {"all_members_10d_mean_net_pct": round(b["mean_pct"], 2), "all_members_10d_win_rate_pct": round(b["win_rate"] * 100, 1),
            "all_members_10d_q10_pct": round(b["q10_pct"], 2), "all_members_10d_q50_pct": round(b["q50_pct"], 2),
            "all_members_10d_q90_pct": round(b["q90_pct"], 2), "base_rate_samples": b["n"]}


def stock_history(symbol: str) -> dict[str, float]:
    p = panel()
    c = p["close"].get(symbol)
    if c is None:
        return {}
    c = c.dropna()
    c3 = c[c.index >= c.index[-1] - pd.DateOffset(years=3)]
    d1 = c3.pct_change().dropna()
    h10 = (c3.shift(-H) / c3 - 1).dropna()
    return {"own_worst_1d_move_pct": round(float(d1.min() * 100), 1), "own_1d_move_q01_pct": round(float(d1.quantile(.01) * 100), 1),
            "own_10d_move_q10_pct": round(float(h10.quantile(.1) * 100), 1), "own_10d_move_q90_pct": round(float(h10.quantile(.9) * 100), 1),
            "own_daily_vol_pct": round(float(d1.std() * 100), 2)}


def analog_spread(symbol: str) -> dict[str, float]:
    """Outcome SPREAD of the 300 most similar past situations (no directional skill: see knowledge/lessons.md)."""
    p = panel()
    if symbol not in p["close"].columns:
        return {}
    row = np.array([[p["feats"][k][symbol].iloc[-1] for k in FEATURES]], dtype=float)
    if not np.isfinite(row).all():
        return {}
    r = p["engine"].predict(row).iloc[0]
    return {"analog_mean_10d_net_pct": round(float(r["mean"] * 100), 2), "analog_win_rate_pct": round(float(r["pwin"] * 100), 1),
            "analog_worst_20pct_10d_pct": round(float(r["q20"] * 100), 2), "analog_adverse_move_q20_pct": round(float(r["mae_q20"] * 100), 2),
            "analog_adverse_move_q10_pct": round(float(r["mae_q10"] * 100), 2), "analog_favourable_move_q50_pct": round(float(r["mfe_q50"] * 100), 2),
            "analog_similarity_distance": round(float(r["dist"]), 2)}


def retrieve(queries: list[str], k: int = 2) -> list[dict]:
    from knowledge import KnowledgeBase
    kb = KnowledgeBase.load()
    seen, out = set(), []
    for q in queries:
        for r in kb.retrieve(q, k):
            key = (r["source"], r["locator"])
            if key not in seen:
                seen.add(key)
                out.append({"id": f"K{len(out) + 1}", "source": r["source"], "locator": r["locator"], "claim_type": r["claim_type"], "snippet": r["text"][:350]})
    return out


def card_facts(card: dict, regime: dict | None = None) -> dict[str, float | str]:
    p = card["plan"]
    entry, stop, target, qty = float(p["entry_limit"]), float(p["stop_loss"]), float(p["target"]), int(p["qty"])
    f: dict[str, float | str] = {
        "symbol": card["symbol"], "decision": card["decision"], "state": card["state"], "entry_limit": entry, "stop_loss": stop, "target": target,
        "close": float(card["close"]), "quantity": qty, "risk_inr": float(p.get("risk_inr", 0)), "est_cost_inr": float(p.get("est_cost_inr", 0)),
        "net_rr_after_cost": float(p.get("net_rr_after_cost", 0)), "stop_distance_pct": round((entry - stop) / entry * 100, 2),
        "target_distance_pct": round((target - entry) / entry * 100, 2), "time_stop_sessions": float(p.get("time_stop_sessions", 10)),
        "capital_used_inr": float(p.get("capital_used_inr", 0)), "momentum_score": float(card.get("momentum_score") or 0),
    }
    if card.get("p_false_breakout") is not None:
        f["p_false_breakout"] = float(card["p_false_breakout"])
    if regime:
        f["market_stance"] = str(regime.get("stance", ""))
        f["size_multiplier"] = float(regime.get("size_multiplier", 1))
    return f
