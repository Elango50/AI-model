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
_REAL_POST = requests.post


def send(kind: str, message: str, *, severity: str = "CRITICAL", min_interval: float = MIN_INTERVAL_SEC) -> bool:
    """Returns True if a notification was dispatched (False when throttled, not configured or the send failed)."""
    log = logging_setup.get("alerts")
    log.error(message, extra={"ctx": {"kind": kind, "severity": severity}})
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")
    if not (token and chat):
        return False
    if os.getenv("PYTEST_CURRENT_TEST") and requests.post is _REAL_POST:
        return False                   # belt and braces: a test run never sends to the real Telegram bot
    now = time.monotonic()
    with _lock:
        if now - _last.get(kind, -1e9) < min_interval:
            return False
        _last[kind] = now
    text = f"[{severity}] {kind.replace('_', ' ')}\n{message}"[:3500]
    for _attempt in (1, 2):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              json={"chat_id": chat, "text": text}, timeout=8)
            if r.ok:
                return True
            log.error(f"telegram HTTP {r.status_code}: {r.text[:120].replace(token, '<token>')}")
            if r.status_code < 500 and r.status_code != 429:
                break
        except Exception as e:
            log.error(f"telegram send failed: {type(e).__name__}: {str(e).replace(token, '<token>')[:120]}")
        time.sleep(1)
    with _lock:
        _last.pop(kind, None)          # a failed send must not suppress the next attempt
    return False
