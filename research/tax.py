"""Delivery (CNC) swing tax ESTIMATE from closed swing trades. Assumptions in config `tax_swing`; not tax advice."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

CFG = Path(__file__).resolve().parents[1] / "config" / "trading_config.yaml"


def rates() -> dict[str, float]:
    try:
        raw = (yaml.safe_load(CFG.read_text(encoding="utf-8")) or {}).get("tax_swing") or {}
    except Exception:
        raw = {}
    return {"stcg_rate_pct": float(raw.get("stcg_rate_pct", 20.0)), "cess_pct": float(raw.get("cess_pct", 4.0))}


def indian_fy(d: date) -> str:
    y = d.year if d.month >= 4 else d.year - 1
    return f"FY{y}-{str(y + 1)[2:]}"


def estimate(closed: list[dict]) -> dict:
    """closed: rows with net_pnl, entry_px, exit_px, qty, exit_date. Net P&L is already after charges.
    Losses offset gains within the FY (carry-forward ignored). Returns per-FY gross turnover, net STCG, est. tax."""
    r = rates()
    by: dict[str, dict] = {}
    for p in closed:
        if p.get("net_pnl") is None or not p.get("exit_date"):
            continue
        fy = indian_fy(date.fromisoformat(str(p["exit_date"])[:10]))
        b = by.setdefault(fy, {"trades": 0, "net_gain": 0.0, "turnover": 0.0})
        b["trades"] += 1
        b["net_gain"] += float(p["net_pnl"])
        b["turnover"] += float((p.get("entry_px") or 0) + (p.get("exit_px") or 0)) * float(p.get("qty") or 0)
    out = {}
    for fy, b in by.items():
        taxable = max(0.0, b["net_gain"])
        tax = taxable * r["stcg_rate_pct"] / 100 * (1 + r["cess_pct"] / 100)
        out[fy] = {"trades": b["trades"], "net_gain": round(b["net_gain"], 2), "turnover": round(b["turnover"], 2),
                   "est_tax": round(tax, 2), "post_tax": round(b["net_gain"] - tax, 2)}
    return {"basis": f"STCG {r['stcg_rate_pct']:g}% + {r['cess_pct']:g}% cess on net gains (assumption; not tax advice)", "by_fy": out}
