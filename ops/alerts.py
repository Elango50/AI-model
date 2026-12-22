"""Critical-event alerts. Telegram if TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID are set; always logs. Rate-limited."""
from __future__ import annotations

import os
import threading
import time

import requests

from . import logging_setup

_last: dict[str, float] = {}
_lock = threading.Lock()
MIN_INTERVAL_SEC = 300.0


def send(kind: str, message: str, *, severity: str = "CRITICAL", min_interval: float = MIN_INTERVAL_SEC) -> bool:
    """Returns True if a notification was dispatched (False when throttled or not configured)."""
    logging_setup.get("alerts").error(message, extra={"ctx": {"kind": kind, "severity": severity}})
    now = time.monotonic()
    with _lock:
        if now - _last.get(kind, -1e9) < min_interval:
            return False
        _last[kind] = now
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if not (token and chat):
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": f"[{severity}] {kind}: {message}"[:3500]}, timeout=5)
        return r.ok
    except Exception:
        return False
