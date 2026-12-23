"""Default SYNC steps for the Intraday + Swing tabs (see ops.sync)."""
from __future__ import annotations

import json
from typing import Any, Callable

from research.universe import swing_symbols
from execution import modes
from execution.reconcile import reconcile_live
from execution.swing_book import SwingBook
from research.data import load_daily, refresh_daily, refresh_extras, refresh_recent
from signals import swing_suggest as ss
from . import alerts, backup as backup_mod
from .store import Store


def make_gate(store: Store, broker_getter: Callable[[], Any]) -> Callable[[str], tuple[bool, str]]:
    """PAPER is always allowed (forward-testing produces the evidence). LIVE needs every safeguard simultaneously."""
    def gate(mode: str) -> tuple[bool, str]:
        if mode == "PAPER":
            return True, ""
        why = []
        if ss._validation_status()["status"] != "PROMOTED":
            why.append("strategy not PROMOTED")
        if (store.get("model_health") or {}).get("status") != "OK":
            why.append(f"model health {(store.get('model_health') or {}).get('status', 'unknown')}")
        if store.get("live_frozen", False):
            why.append("reconciliation mismatch: live frozen")
        b = broker_getter()
        if b is None or not getattr(b, "connected", False) or not getattr(b, "live_orders_armed", False):
            why.append("broker not connected/armed")
        return (not why), ("LIVE blocked: " + "; ".join(why)) if why else ""
    return gate


def current_card_map(store_json_path=ss.OUT_JSON) -> tuple[dict[str, dict], str | None]:
    if not store_json_path.exists():
        return {}, None
    d = json.loads(store_json_path.read_text(encoding="utf-8"))
    return {c["symbol"]: c for c in d.get("suggestions", [])}, d.get("data_asof")


def build_steps(store: Store, book: SwingBook, broker_getter: Callable[[], Any], intraday_hooks: dict[str, Callable[[], Any]] | None = None):
    symbols = swing_symbols()
    gate = make_gate(store, broker_getter)
    hooks = intraday_hooks or {}

    def data(opts):
        opts["_progress"]("downloading prices + global series (full 10y refresh takes ~1-2 min)" if opts.get("full_refresh") else "downloading latest bars for %d symbols" % len(symbols))
        if opts.get("full_refresh"):
            a, b = refresh_daily(symbols, 10), refresh_extras(10)
            return f"FULL refresh: {a['rows']} rows, {a['symbols']} symbols to {a['last']}; extras {b}"
        out = f"incremental: {refresh_recent(symbols)}"
        try:
            from research.gapfill import fill_gaps
            g = fill_gaps()
            if g["stocks_filled"] or g["index_filled"]:
                out += f"; filled Yahoo gaps: {g['stocks_filled']} stock bars + {g['index_filled']} index bars ({', '.join(g['dates'])})"
        except Exception as e:                       # a gap-fill failure must not fail the sync
            out += f"; gap-fill skipped ({type(e).__name__})"
        return out

    def corporate(opts):
        from . import corp_watch
        res = corp_watch.run_once(symbols, [p["symbol"] for p in book.active()], opts["_progress"])
        return f"{res['symbols']} symbols; {res['with_events']} with recent splits/bonuses; {res['flagged_news']} with corporate-action news"

    def retrain(opts):
        from research import false_breakout
        res = false_breakout.main(progress=opts["_progress"])
        r = res["registry"]
        return f"challenger {r['version']}: {'PROMOTED' if r['promoted'] else 'kept champion'} ({r['reason']}); mean OOS AUC {res['mean_oos_auc']:.3f}"

    def suggestions(opts):
        out = ss.build(ss._capital(), refresh=False, with_context=not opts.get("skip_context"), store=store, progress=opts["_progress"])
        n_take = sum(c["decision"] == "TAKE_AT_OPEN" for c in out["suggestions"])
        return (f"as of {out['data_asof']}: {len(out['suggestions'])} cards ({n_take} take, {len(out['avoid'])} avoided); "
                f"health {out['health']['status']}, drift {out['drift']['status']}, outcomes resolved {out['outcomes_resolved_now']}")

    def positions(opts):
        opts["_progress"]("loading prices and replaying paper positions")
        d = load_daily(symbols)
        ss._drop_partial_bar(d)
        ev = book.process_paper(d)
        b = broker_getter()
        if b is not None and getattr(b, "connected", False):
            today = max(df.index[-1] for df in d.values()).date().isoformat()
            ev += book.sync_live(b, d, today)
            ev.append("reconcile: " + reconcile_live(store, b.holdings())["status"])
        s = book.summary()
        return f"{s['active']} active, {s['closed']} closed, net {s['net_pnl']}; events: {'; '.join(ev) or 'none'}"

    def auto(opts):
        health = (store.get("model_health") or {}).get("status", "unknown")
        blockers = modes.auto_blockers("swing", promoted=ss._validation_status()["status"] == "PROMOTED", health=health, data_fresh=health != "STALE")
        if modes.get_mode(store, "swing") != "AUTO":
            return "swing mode is MANUAL: nothing auto-entered"
        if blockers:
            store.put("mode:swing", "MANUAL")
            return "AUTO disengaged -> MANUAL: " + "; ".join(blockers)
        cards, asof = current_card_map()
        b = broker_getter()
        mode = "LIVE" if gate("LIVE")[0] else "PAPER"
        done = []
        for sym, c in cards.items():
            if c["decision"] == "TAKE_AT_OPEN":
                ok, msg, _ = book.enter(c, asof, mode, gate, b)
                done.append(f"{sym}:{'ok' if ok else msg}")
        return f"AUTO ({mode}): " + (", ".join(done) or "no TAKE cards")

    def intraday(opts):
        if not hooks:
            return "no intraday hooks registered"
        parts = []
        for name, fn in hooks.items():
            opts["_progress"](f"running {name}…")
            r = fn()
            parts.append(f"{name}: {'ok' if (isinstance(r, dict) and r.get('ok', True)) else r}")
        return "; ".join(parts)

    def backup(opts):
        return "snapshot " + backup_mod.snapshot(store)

    return [
        ("data", data, lambda o: o.get("data", True)),
        ("corporate", corporate, lambda o: not o.get("skip_context")),
        ("retrain", retrain, lambda o: bool(o.get("retrain"))),
        ("suggestions", suggestions, lambda o: True),
        ("positions", positions, lambda o: True),
        ("auto", auto, lambda o: True),
        ("intraday", intraday, lambda o: bool(o.get("intraday"))),
        ("backup", backup, lambda o: True),
    ]
