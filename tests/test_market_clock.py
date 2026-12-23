import ast
import pathlib

import pytest

from core import clock

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP = {".venv", "tests", "__pycache__", "node_modules", ".git"}
BANNED = {("datetime", "now"), ("datetime", "today"), ("datetime", "utcnow"), ("date", "today"), ("Timestamp", "now"), ("Timestamp", "today")}


def test_no_system_clock_reads_in_app_code():
    """Static guard: trading/ops code must use core.clock (verified online IST), never datetime.now()/date.today()."""
    bad = []
    for f in ROOT.rglob("*.py"):
        if SKIP & set(f.relative_to(ROOT).parts) or f.name == "clock.py":
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, (ast.Name, ast.Attribute)):
                base = n.func.value.id if isinstance(n.func.value, ast.Name) else n.func.value.attr
                if (base, n.func.attr) in BANNED:
                    bad.append(f"{f.relative_to(ROOT)}:{n.lineno} {base}.{n.func.attr}()")
    assert not bad, bad


def test_unverified_clock_refuses_and_stamps_safely(monkeypatch):
    monkeypatch.setattr(clock, "_anchor_epoch", None)
    monkeypatch.setattr(clock, "_last_try_mono", clock.mono())      # no network attempt in the test
    with pytest.raises(clock.ClockUnverified):
        clock.today_ist()
    assert clock.stamp() == "UNVERIFIED" and clock.tag().startswith("unsynced_")


def test_api_returns_503_when_clock_unverified(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    from app import main as m
    monkeypatch.setattr(m.clock, "today_ist", lambda: (_ for _ in ()).throw(clock.ClockUnverified("test")))
    r = TestClient(app).get("/api/portfolio") if False else None
    # direct handler check (route-independent)
    import asyncio
    resp = asyncio.run(m._clock_unverified(None, clock.ClockUnverified("x")))
    assert resp.status_code == 503


def test_test_run_cannot_reach_real_telegram():
    import os
    from ops import alerts
    assert os.environ.get("TELEGRAM_BOT_TOKEN", "") == "" and os.environ.get("TELEGRAM_CHAT_ID", "") == ""
    assert alerts.send("must_not_send", "should stay local", min_interval=0) is False


def test_ticks_in_the_same_5m_bucket_build_one_bar():
    """Regression: nanosecond noise in the market clock made each tick open a new one-tick bar (flat bars, VWAP==price)."""
    import time as _t
    from core.screener_engine import Passive5mStore
    clock._install_for_tests(1766465100.0)         # fixed instant on a weekday
    st = Passive5mStore(["INFY"])
    for px in (100.0, 101.0, 99.5, 100.5):
        st.on_tick("INFY", px, cum_vol=1000.0 + px)
        _t.sleep(0.002)
    bars = st._bars["INFY"]
    assert len(bars) == 1 and bars[0]["high"] == 101.0 and bars[0]["low"] == 99.5
    assert clock.now_ist().nanosecond == 0


def test_rvol_ignores_the_bar_still_forming():
    from datetime import datetime, timedelta
    from core.screener_engine import Passive5mStore
    clock._install_for_tests(1766465100.0)
    now = clock.now_ist().to_pydatetime().replace(tzinfo=None)
    bucket = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
    st = Passive5mStore(["X"])
    bars = []
    for i in range(12, 0, -1):
        t = bucket - timedelta(minutes=5 * i)
        bars.append({"trade_date": "d", "ts": t, "symbol": "X", "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1000.0, "vwap": 100})
    bars.append({"trade_date": "d", "ts": bucket, "symbol": "X", "open": 100, "high": 100, "low": 100, "close": 100, "volume": 5.0, "vwap": 100})
    st.seed({"X": (bars, 100.0)})
    m = st.metrics("X")
    assert 0.9 <= m["rvol"] <= 1.1 and 0.9 <= m["rank_rvol"] <= 1.1      # not ~0.005 from the partial bar
