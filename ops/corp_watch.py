"""Keeps corporate-action/news data fresh without waiting for a manual Sync, and warns about held stocks."""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Iterable

from signals import corp_actions
from . import alerts, logging_setup

INTERVAL_SEC = 30 * 60


def run_once(symbols: Iterable[str], held: Iterable[str] = (), progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    res = corp_actions.refresh(list(symbols), progress=progress)
    for sym in sorted(set(held)):
        st = corp_actions.status(sym)
        if st["block"] or st["caution"]:
            ev = (st["events"] or [{}])[0].get("ex_date", "news")
            alerts.send(f"corp_{sym}_{ev}", f"{sym}: " + "; ".join(st["reasons"] or st["notes"]), severity="WARN", min_interval=86400)
    return res


async def loop(symbols_fn: Callable[[], list[str]], held_fn: Callable[[], list[str]]) -> None:
    log = logging_setup.get("corp_watch")
    while True:
        try:
            res = await asyncio.to_thread(run_once, symbols_fn(), held_fn())
            log.info("corporate actions refreshed", extra={"ctx": res})
        except Exception as e:                       # never let the watcher die
            log.error("corporate-action refresh failed: %s", e)
        await asyncio.sleep(INTERVAL_SEC)
