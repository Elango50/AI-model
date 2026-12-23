"""Baseline: the benchmark every idea must beat - the broad equal-weight Nifty 100 basket (or an index fund).

Informational plan only: shows what an equal-weight basket would need at the configured capital and the measured evidence.
The app never places basket orders."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from research.data import load_daily
from research.universe import swing_symbols
from . import swing_suggest

ROOT = Path(__file__).resolve().parents[1]


def plan(capital: float | None = None) -> dict[str, Any]:
    cap = float(capital or swing_suggest._capital())
    syms = swing_symbols()
    data = load_daily(syms)
    px = {s: float(d["close"].iloc[-1]) for s, d in data.items() if s in syms and len(d)}
    n = len(px)
    per = cap / n if n else 0.0
    rows = [{"symbol": s, "price": round(p, 2), "qty": int(math.floor(per / p)), "value": round(math.floor(per / p) * p, 0)} for s, p in sorted(px.items())]
    affordable = [r for r in rows if r["qty"] >= 1]
    deployed = sum(r["value"] for r in affordable)
    rep: dict[str, Any] = {}
    f = ROOT / "models" / "basket_filter_report.json"
    if f.exists():
        r = json.loads(f.read_text(encoding="utf-8"))
        b, i = r["basket"]["all"], r["index"]["all"]
        rep = {"basket_cagr_pct": round(b["cagr"] * 100, 1), "basket_sharpe": round(b["sharpe"], 2), "basket_max_drawdown_pct": round(b["max_dd"] * 100, 0),
               "index_cagr_pct": round(i["cagr"] * 100, 1), "index_sharpe": round(i["sharpe"], 2), "index_max_drawdown_pct": round(i["max_dd"] * 100, 0),
               "period": f"{r['meta']['start']} onward, point-in-time members, after costs"}
    return {
        "capital": cap, "stocks": n, "per_stock_inr": round(per, 0), "affordable_stocks": len(affordable), "deployed_inr": deployed,
        "rows": rows, "evidence": rep,
        "advice": ("At this capital a stock-by-stock equal-weight basket is impractical: only "
                   f"{len(affordable)} of {n} stocks can be bought (one share or more) at an equal weight of INR {per:,.0f}. "
                   "A Nifty 50 or Nifty 100 index fund/ETF holds the same stocks at once with far lower costs and is the realistic baseline.")
        if len(affordable) < 0.8 * max(n, 1) else
        "An equal-weight basket is feasible at this capital; rebalance at most monthly to keep costs low.",
        "note": "Benchmark and comparison only. Past results do not predict future returns; the basket fell about 40% at its worst.",
    }
