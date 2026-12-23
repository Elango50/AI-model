"""Broker <-> local book reconciliation for LIVE swing positions. Mismatch => alert + freeze flag (no new live entries)."""
from __future__ import annotations

from typing import Any

from ops import alerts
from ops.store import Store

_SYM_KEYS = ("displaySymbol", "symbol", "tradingSymbol", "trading_symbol", "tradingsymbol", "trdSym", "instrumentName")
_QTY_KEYS = ("quantity", "holdingsQty", "qty", "sellableQuantity", "netQty")


def _sym(row: dict) -> str:
    for k in _SYM_KEYS:
        v = row.get(k)
        if v:
            s = str(v).upper()
            return s[:-3] if s.endswith("-EQ") else s
    return ""


def _qty(row: dict) -> int:
    for k in _QTY_KEYS:
        if row.get(k) not in (None, ""):
            try:
                return int(float(row[k]))
            except (TypeError, ValueError):
                continue
    return 0


def reconcile_live(store: Store, holdings: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare LIVE OPEN positions with broker holdings. Holdings settle T+1, so only positions older than one session are required."""
    book = {r["symbol"]: r for r in store.query("SELECT * FROM swing_positions WHERE mode='LIVE' AND status IN ('OPEN','EXIT_DUE')")}
    held = {}
    for h in holdings:
        s = _sym(h)
        if s:
            held[s] = held.get(s, 0) + _qty(h)
    issues = []
    for sym, p in book.items():
        if held.get(sym, 0) < p["qty"]:
            issues.append(f"{sym}: book qty {p['qty']} but broker holds {held.get(sym, 0)} (may be T+1 settlement; verify)")
    tracked = set(book)
    extra = [f"{s}: broker holds {q} not in swing book" for s, q in held.items() if q > 0 and s not in tracked]
    status = "OK" if not issues else "MISMATCH"
    store.put("reconcile", {"status": status, "issues": issues, "info": extra[:20]})
    if issues:
        store.put("live_frozen", True)
        alerts.send("swing_reconcile", "; ".join(issues)[:500])
    else:
        store.put("live_frozen", False)
    return {"status": status, "issues": issues, "info": extra[:20]}
