"""MANUAL <-> AUTO switch per tab. AUTO is a privilege, not a preference: every condition is re-checked at use time."""
from __future__ import annotations

from ops.store import Store

TABS = ("intraday", "swing")


def get_mode(store: Store, tab: str) -> str:
    return store.get(f"mode:{tab}", "MANUAL")


def auto_blockers(tab: str, *, promoted: bool, health: str, data_fresh: bool, live_feed: bool = True) -> list[str]:
    """Intraday AUTO trades PAPER by default (that is how evidence is built) and goes LIVE only if live orders are armed AND
    the intraday model approves; so it needs real prices, not a promotion. Swing AUTO still needs promotion + model health."""
    b = []
    if tab == "intraday":
        if not live_feed:
            b.append("AUTO needs the real Kotak price feed (connect Kotak); simulated prices would produce meaningless trades")
        if not data_fresh:
            b.append("price data is stale")
        return b
    if not promoted:
        b.append("no strategy has passed the out-of-sample promotion gate")
    if health != "OK":
        b.append(f"model health is {health}")
    if not data_fresh:
        b.append("price data is stale")
    return b


def set_mode(store: Store, tab: str, mode: str, *, promoted: bool, health: str, data_fresh: bool, live_feed: bool = True) -> tuple[bool, str]:
    mode = mode.upper()
    if tab not in TABS or mode not in ("MANUAL", "AUTO"):
        return False, "tab must be intraday|swing and mode MANUAL|AUTO"
    if mode == "AUTO":
        blockers = auto_blockers(tab, promoted=promoted, health=health, data_fresh=data_fresh, live_feed=live_feed)
        if blockers:
            return False, "AUTO refused: " + "; ".join(blockers)
    store.put(f"mode:{tab}", mode)
    return True, f"{tab} mode = {mode}"
