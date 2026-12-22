"""Portfolio-level risk limits for the swing book (concentration, heat, drawdown lock, liquidity).

Per-card sizing only bounds the risk of ONE trade; taking six cards at once without these limits could put
6 x 0.5% at risk in one sector. `check` is called before every PAPER or LIVE entry and is also shown on cards.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CFG = Path(__file__).resolve().parents[1] / "config" / "trading_config.yaml"
PROFILE_DEFAULTS = {"max_monthly_loss_pct": 6.0, "max_live_orders_per_day": 10, "max_card_age_days": 4, "max_entry_vs_close_pct": 3.0}
DEFAULTS = {"max_positions": 6, "max_per_sector": 2, "max_open_risk_pct": 3.0, "max_deployed_pct": 80.0,
            "drawdown_lock_pct": 5.0, "max_adv_participation_pct": 1.0}


def limits() -> dict[str, float]:
    try:
        raw = (yaml.safe_load(CFG.read_text(encoding="utf-8")) or {}).get("swing_risk") or {}
    except Exception:
        raw = {}
    return {**DEFAULTS, **{k: float(v) for k, v in raw.items() if k in DEFAULTS}}


def profile() -> dict[str, float]:
    try:
        raw = (yaml.safe_load(CFG.read_text(encoding="utf-8")) or {}).get("risk_profile") or {}
    except Exception:
        raw = {}
    return {**PROFILE_DEFAULTS, **{k: float(v) for k, v in raw.items() if k in PROFILE_DEFAULTS}}


def order_guard(card: dict, signal_date: str, mode: str, live_orders_today: int, today: str) -> list[str]:
    """Fat-finger / stale-data guards from the personal risk profile. LIVE gets all checks; PAPER only the staleness one."""
    from datetime import date
    pr = profile()
    why: list[str] = []
    try:
        age = (date.fromisoformat(today) - date.fromisoformat(signal_date)).days
        if age > pr["max_card_age_days"]:
            why.append(f"idea is {age} days old (limit {int(pr['max_card_age_days'])}): run Sync first")
    except ValueError:
        pass
    if mode.upper() == "LIVE":
        ref = card.get("close")
        if ref and card["plan"]["entry_limit"] > ref * (1 + pr["max_entry_vs_close_pct"] / 100):
            why.append(f"entry limit {card['plan']['entry_limit']} is more than {pr['max_entry_vs_close_pct']:g}% above the reference close {ref}")
        if live_orders_today >= pr["max_live_orders_per_day"]:
            why.append(f"daily live-order cap reached ({int(pr['max_live_orders_per_day'])})")
    return why


def drawdown_pct(closed_pnl_in_order: list[float], capital: float) -> float:
    """Current drawdown of the cumulative closed net P&L from its peak, in % of capital (>= 0)."""
    cum = peak = 0.0
    for x in closed_pnl_in_order:
        cum += x
        peak = max(peak, cum)
    return round((peak - cum) / capital * 100, 2) if capital else 0.0


def usage(active: list[dict], closed_pnl: list[float], capital: float, sectors: dict[str, str], lim: dict | None = None, month_pnl: float = 0.0) -> dict[str, Any]:
    lim = lim or limits()
    heat = sum(max(p["entry_limit"] - p["stop"], 0) * p["qty"] for p in active)
    deployed = sum(p["entry_limit"] * p["qty"] for p in active)
    per_sector: dict[str, int] = {}
    for p in active:
        sec = sectors.get(p["symbol"], "OTHER")
        per_sector[sec] = per_sector.get(sec, 0) + 1
    dd = drawdown_pct(closed_pnl, capital)
    mloss = profile()["max_monthly_loss_pct"]
    month_pct = round(month_pnl / capital * 100, 2) if capital else 0.0
    return {"limits": lim, "positions": len(active), "heat_pct": round(heat / capital * 100, 2) if capital else 0.0,
            "deployed_pct": round(deployed / capital * 100, 1) if capital else 0.0, "per_sector": per_sector,
            "drawdown_pct": dd, "month_pnl_pct": month_pct, "month_loss_limit_pct": mloss,
            "locked": dd >= lim["drawdown_lock_pct"] or month_pct <= -mloss}


def check(card: dict, active: list[dict], closed_pnl: list[float], capital: float, sectors: dict[str, str],
          lim: dict | None = None, month_pnl: float = 0.0) -> tuple[bool, list[str]]:
    """(ok, reasons). Reasons are human-readable and shown in the UI."""
    lim = lim or limits()
    u = usage(active, closed_pnl, capital, sectors, lim, month_pnl)
    p = card["plan"]
    why: list[str] = []
    if u["month_pnl_pct"] <= -u["month_loss_limit_pct"]:
        why.append(f"monthly loss limit: {u['month_pnl_pct']}% this month (limit -{u['month_loss_limit_pct']}%); no new entries")
    elif u["locked"]:
        why.append(f"drawdown lock: book is {u['drawdown_pct']}% below its peak (limit {lim['drawdown_lock_pct']}%); no new entries")
    if u["positions"] >= lim["max_positions"]:
        why.append(f"max positions {int(lim['max_positions'])} reached")
    sec = card.get("sector") or sectors.get(card["symbol"], "OTHER")
    if u["per_sector"].get(sec, 0) >= lim["max_per_sector"]:
        why.append(f"sector cap: already {u['per_sector'][sec]} in {sec} (limit {int(lim['max_per_sector'])})")
    add_heat = (p["entry_limit"] - p["stop_loss"]) * p["qty"] / capital * 100 if capital else 0
    if u["heat_pct"] + add_heat > lim["max_open_risk_pct"] + 1e-9:
        why.append(f"portfolio heat {u['heat_pct']:.2f}% + {add_heat:.2f}% would exceed {lim['max_open_risk_pct']}%")
    add_dep = p["entry_limit"] * p["qty"] / capital * 100 if capital else 0
    if u["deployed_pct"] + add_dep > lim["max_deployed_pct"] + 1e-9:
        why.append(f"deployed {u['deployed_pct']:.0f}% + {add_dep:.0f}% would exceed {lim['max_deployed_pct']:.0f}%")
    return (not why), why
