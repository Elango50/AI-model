"""Trusted online IST market clock.

STRICT GUARDRAIL: The local system wall clock and timezone are NEVER read anywhere
in this module. Time is derived strictly from HTTP `Date` headers of multiple
public HTTPS servers (median adjusted for half round-trip latency) anchored to
`time.monotonic()`.

If no verified online reading is available, `now_ist()` raises `ClockUnverified`
and `clock_snapshot()` reports `synced=False` / `market_open=False` so trading
actions are safely suspended.
"""
from __future__ import annotations

import statistics
import threading
import time
from datetime import datetime, time as dtime
from email.utils import parsedate_to_datetime
from typing import Any

import pandas as pd
import requests

from .config import SessionConfig

IST = "Asia/Kolkata"
SOURCES = (
    "https://www.google.com",
    "https://www.cloudflare.com",
    "https://www.microsoft.com",
    "https://query1.finance.yahoo.com",
)
RESYNC_S = 300.0
RETRY_S = 30.0
STALE_S = 900.0


class ClockUnverified(RuntimeError):
    """No online market time reading is available; refusing to use local clock."""


_lock = threading.Lock()
_anchor_epoch: float | None = None
_anchor_mono = 0.0
_last_ok_mono = -1e9
_last_try_mono = -1e9
_syncing = False
_detail = "never synced"


def mono() -> float:
    return time.monotonic()


def sync(timeout: float = 4.0) -> bool:
    """Fetch fresh online UTC time via HTTP Date headers and anchor to monotonic clock."""
    global _anchor_epoch, _anchor_mono, _last_ok_mono, _last_try_mono, _detail
    readings: list[tuple[float, float]] = []
    used: list[str] = []
    for url in SOURCES:
        try:
            m0 = mono()
            r = requests.head(url, timeout=timeout, allow_redirects=False)
            m1 = mono()
            d = r.headers.get("Date")
            if not d:
                continue
            srv = parsedate_to_datetime(d).timestamp() + 0.5
            readings.append((srv, (m0 + m1) / 2.0))
            used.append(url.split("//")[1].split("/")[0])
        except Exception:
            continue

    now_m = mono()
    with _lock:
        _last_try_mono = now_m
        if readings:
            _anchor_epoch = statistics.median(srv + (now_m - m_mid) for srv, m_mid in readings)
            _anchor_mono = now_m
            _last_ok_mono = now_m
            _detail = f"{len(readings)} server(s): {', '.join(used)}"
            return True
        _detail = (
            "no time server reachable"
            + (" (running on last verified anchor)" if _anchor_epoch is not None else " (local clock blocked)")
        )
        return False


def _bg_sync() -> None:
    global _syncing
    try:
        sync()
    finally:
        with _lock:
            _syncing = False


def _maybe_sync() -> None:
    global _syncing
    with _lock:
        has_anchor = _anchor_epoch is not None
        last_try = _last_try_mono
        last_ok = _last_ok_mono
        busy = _syncing

    if not has_anchor:
        if mono() - last_try > RETRY_S:
            sync()
        return

    interval = RESYNC_S if (mono() - last_ok <= STALE_S) else RETRY_S
    if (mono() - last_try > interval) and not busy:
        with _lock:
            if not _syncing:
                _syncing = True
                threading.Thread(target=_bg_sync, daemon=True, name="ist-clock-sync").start()


def epoch() -> float:
    _maybe_sync()
    with _lock:
        if _anchor_epoch is None:
            raise ClockUnverified("Online IST time unavailable — refusing to use local clock")
        age_s = mono() - _last_ok_mono
        if age_s > STALE_S:
            raise ClockUnverified(
                f"Online IST time stale ({age_s:.0f}s > {STALE_S:.0f}s) — refusing to use stale clock"
            )
        return _anchor_epoch + (mono() - _anchor_mono)


def now_ist() -> pd.Timestamp:
    """Verified current market time in IST. Raises ClockUnverified if unsynced."""
    # floor to microseconds: stray nanoseconds made every tick look like a new 5-minute bucket
    return pd.Timestamp(epoch(), unit="s", tz="UTC").tz_convert(IST).floor("us")


def now_ist_or_none() -> pd.Timestamp | None:
    try:
        return now_ist()
    except ClockUnverified:
        return None


def now_ist_naive() -> datetime:
    """Verified IST datetime without tzinfo (for DuckDB TIMESTAMP storage)."""
    return now_ist().to_pydatetime().replace(tzinfo=None)


def today_ist():
    """Verified current market date (IST). Raises ClockUnverified; never reads the local clock."""
    return now_ist().date()


def stamp() -> str:
    """ISO IST timestamp (seconds) for records/audit. Returns 'UNVERIFIED' rather than ever using the local clock."""
    n = now_ist_or_none()
    return n.strftime("%Y-%m-%dT%H:%M:%S") if n is not None else "UNVERIFIED"


def tag(fmt: str = "%Y%m%d_%H%M%S") -> str:
    """IST-based tag for file names / model versions; unique 'unsynced_xxxx' fallback if the clock is unverified."""
    n = now_ist_or_none()
    if n is not None:
        return n.strftime(fmt)
    import uuid
    return f"unsynced_{uuid.uuid4().hex[:8]}"


def hms() -> str:
    n = now_ist_or_none()
    return n.strftime("%H:%M:%S") if n is not None else "--:--:--"


def parse_hhmm(hhmm: str) -> dtime:
    h, m = hhmm.strip().split(":")
    return dtime(int(h), int(m))


def hhmm_to_minutes(hhmm: str) -> int:
    t = parse_hhmm(hhmm)
    return t.hour * 60 + t.minute


def minutes_of_day(dt: pd.Timestamp | datetime) -> int:
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(IST)
    return ts.hour * 60 + ts.minute


def status() -> dict[str, Any]:
    with _lock:
        anchored = _anchor_epoch is not None
        age_s = round(mono() - _last_ok_mono, 1) if anchored else None
        fresh = anchored and (mono() - _last_ok_mono) <= STALE_S
        detail = _detail
    return {"synced": bool(fresh), "anchored": anchored, "age_s": age_s, "detail": detail}


def is_trading_day(dt: pd.Timestamp | None = None) -> bool:
    d = dt if dt is not None else now_ist_or_none()
    if d is None:
        return False
    return d.weekday() < 5


def is_market_open(session: SessionConfig, dt: pd.Timestamp | None = None) -> bool:
    st = status()
    if not st["synced"]:
        return False
    d = dt if dt is not None else now_ist_or_none()
    if d is None or not is_trading_day(d):
        return False
    m = minutes_of_day(d)
    return hhmm_to_minutes(session.market_open) <= m < hhmm_to_minutes(session.market_close)


def session_phase(session: SessionConfig, dt: pd.Timestamp | None = None) -> str:
    st = status()
    if not st["synced"]:
        return "CLOCK_UNVERIFIED"
    d = dt if dt is not None else now_ist_or_none()
    if d is None:
        return "CLOCK_UNVERIFIED"
    if not is_trading_day(d):
        return "WEEKEND"
    m = minutes_of_day(d)
    if m < hhmm_to_minutes(session.market_open):
        return "PRE_MARKET"
    if m < hhmm_to_minutes(session.orb_end):
        return "OPENING_RANGE"
    if m < hhmm_to_minutes(session.no_entry_after):
        return "INTRADAY"
    if m < hhmm_to_minutes(session.square_off_at):
        return "NO_NEW_ENTRIES"
    if m < hhmm_to_minutes(session.market_close):
        return "SQUARE_OFF"
    return "CLOSED"


def clock_snapshot(session: SessionConfig) -> dict[str, Any]:
    st = status()
    d = now_ist_or_none()
    if d is None:
        return {
            "ist_iso": None,
            "ist_time": "--:--:--",
            "ist_date": "----/--/--",
            "phase": "CLOCK_UNVERIFIED",
            "market_open": False,
            "synced": False,
            "age_s": None,
            "source": st["detail"],
        }
    return {
        "ist_iso": d.isoformat(),
        "ist_time": d.strftime("%H:%M:%S"),
        "ist_date": d.strftime("%Y-%m-%d"),
        "phase": session_phase(session, d),
        "market_open": is_market_open(session, d),
        "synced": st["synced"],
        "age_s": st["age_s"],
        "source": st["detail"],
    }


def _install_for_tests(epoch_s: float) -> None:
    """Test hook ONLY: anchor clock to a fixed UTC epoch."""
    global _anchor_epoch, _anchor_mono, _last_ok_mono, _last_try_mono, _detail
    with _lock:
        _anchor_epoch = float(epoch_s)
        _anchor_mono = mono()
        _last_ok_mono = _anchor_mono
        _last_try_mono = _anchor_mono
        _detail = "test anchor"
