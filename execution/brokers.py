"""Swing broker selection: 'kotak' (engine's KotakNeoV3Bridge) or 'upstox' (official API adapter). Choice persists in the store.

Both expose the same swing interface: connected, live_orders_armed, arm_live_orders/disarm_live_orders, place_cnc_limit,
place_cnc_sl, cancel_order, order_status, holdings, positions, funds, diag. Switching broker never arms anything and is
refused while LIVE swing positions exist (their stop/exit orders live at the old broker)."""
from __future__ import annotations

from typing import Any, Callable

from ops.store import Store

CHOICES = ("kotak", "upstox")
SWING_INTERFACE = ("place_cnc_limit", "place_cnc_sl", "cancel_order", "order_status", "holdings", "positions", "funds",
                   "arm_live_orders", "disarm_live_orders", "diag")


def get_choice(store: Store) -> str:
    v = store.get("swing_broker", "kotak")
    return v if v in CHOICES else "kotak"


def set_choice(store: Store, name: str) -> tuple[bool, str]:
    if name not in CHOICES:
        return False, f"unknown broker '{name}' (choose {', '.join(CHOICES)})"
    if name == get_choice(store):
        return True, f"already using {name}"
    live = store.query("SELECT COUNT(*) n FROM swing_positions WHERE mode='LIVE' AND status IN ('PENDING','OPEN','EXIT_DUE')")[0]["n"]
    if live:
        return False, f"{live} LIVE swing position(s)/orders exist at the current broker; close or cancel them first"
    store.put("swing_broker", name)
    return True, f"swing broker set to {name} (live orders remain DISARMED until you arm them)"


def make_getter(store: Store, kotak_getter: Callable[[], Any], upstox: Any) -> Callable[[], Any]:
    def get():
        return upstox if get_choice(store) == "upstox" else kotak_getter()
    return get


def conforms(obj: Any) -> list[str]:
    """Names of swing-interface members the object is missing (empty list = compatible)."""
    return [m for m in SWING_INTERFACE if not callable(getattr(obj, m, None))] + (
        [] if hasattr(obj, "live_orders_armed") else ["live_orders_armed"])
