"""Manual SYNC: one button runs the whole learn-and-update loop in order, reports each step, never overlaps itself.

Steps are plain callables registered by `ops.pipeline.build_steps`; this class only orchestrates (single-flight, per-step
status/timing, failure isolation, history in the store, alert on failure).
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from typing import Any, Callable

from . import alerts, logging_setup
from .store import Store

Step = tuple[str, Callable[[dict], str], Callable[[dict], bool]]   # (name, fn(options)->detail, enabled(options))


class SyncManager:
    def __init__(self, store: Store, steps: list[Step]):
        self.store, self.steps = store, steps
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"running": False, "steps": [], "started": None, "finished": None, "ok": None, "options": {}}
        self.log = logging_setup.get("sync")

    def status(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._state, default=str))

    def start(self, options: dict | None = None, *, background: bool = True) -> tuple[bool, str]:
        options = dict(options or {})
        if not self._lock.acquire(blocking=False):
            return False, "a sync is already running"
        plan = [s for s in self.steps if s[2](options)]
        self._state = {"running": True, "current": 0, "started": datetime.now().isoformat(timespec="seconds"), "finished": None, "ok": None,
                       "options": options, "steps": [{"name": n, "status": "pending", "detail": "", "seconds": None} for n, _, _ in plan]}
        run = lambda: self._run(plan, options)  # noqa: E731
        if background:
            threading.Thread(target=run, daemon=True, name="sync").start()
        else:
            run()
        return True, "sync started"

    def _run(self, plan: list[Step], options: dict) -> None:
        try:
            all_ok = True
            for i, (name, fn, _) in enumerate(plan):
                st = self._state["steps"][i]
                st["status"] = "running"
                st["detail"] = "starting…"
                t0 = time.monotonic()
                self._state["current"] = i

                def progress(msg: str, _st=st, _t0=t0) -> None:
                    _st["detail"] = str(msg)[:300]
                    _st["seconds"] = round(time.monotonic() - _t0, 1)
                try:
                    st["detail"] = str(fn({**options, "_progress": progress}))[:500]
                    st["status"] = "ok"
                except Exception as e:  # isolate: later steps still run on whatever data exists
                    all_ok = False
                    st.update(status="failed", detail=f"{type(e).__name__}: {e}"[:500])
                    self.log.exception("sync step failed", extra={"ctx": {"step": name}})
                    alerts.send(f"sync_{name}", f"sync step '{name}' failed: {e}", severity="ERROR", min_interval=900)
                st["seconds"] = round(time.monotonic() - t0, 1)
            self._state.update(ok=all_ok, finished=datetime.now().isoformat(timespec="seconds"))
            self.store.execute("INSERT INTO sync_runs(started,finished,ok,options,steps) VALUES(?,?,?,?,?)",
                               [self._state["started"], self._state["finished"], int(all_ok), json.dumps(options), json.dumps(self._state["steps"])])
        finally:
            self._state["running"] = False
            self._lock.release()
