"""Intraday AUTO: once per bar, best card, PAPER unless armed, never on MOCK/stale feed, disengages on CRITICAL."""
from datetime import datetime
from pathlib import Path

import pytest

from core.screener_engine import CoPilotEngine


@pytest.fixture()
def eng(tmp_path):
    e = CoPilotEngine(feed_mode="MOCK", sqlite_path=tmp_path / "s.sqlite", capital_settings_path=tmp_path / "cap.json")
    calls = []
    e.auto_audit_fn = lambda a, d, ok=True: calls.append((a, d, ok))
    e._calls = calls
    return e


def _prep(e, mode="KOTAK"):
    e.feed_mode = mode
    e.auto_mode_fn = lambda: True
    e._in_screener_window = lambda dt: True
    bucket = e._current_5m_bucket()
    e.last_reselect_bar_ts = bucket
    e.last_tick_mono = __import__("time").monotonic()
    return bucket


def _card(sym, score, **kw):
    return {"symbol": sym, "side": "BUY", "score": score, "sl_price": 90.0, "target_price": 130.0, **kw}


def test_auto_off_or_mock_does_nothing(eng):
    eng.trade_cards = [_card("RELIANCE", 80)]
    entered = []
    eng.paper_enter = lambda *a, **k: entered.append(a) or (True, "ok")
    _prep(eng, "KOTAK"); eng.auto_mode_fn = lambda: False
    eng._auto_intraday_step(datetime.now()); assert not entered
    _prep(eng, "MOCK")
    eng._auto_intraday_step(datetime.now()); assert not entered          # simulated prices never trade


def test_auto_takes_best_card_once_per_bar_as_paper(eng):
    entered = []
    eng.trade_cards = [_card("TCS", 70), _card("INFY", 85), _card("SBIN", 60)]
    eng.paper_enter = lambda *a, **k: entered.append(a[0]) or (True, "locked")
    eng.live_enter = lambda *a, **k: pytest.fail("must not go live while disarmed")
    eng.candles.metrics = lambda s: {"last_tick_age_s": 0.5}
    _prep(eng)
    eng._auto_intraday_step(datetime.now())
    eng._auto_intraday_step(datetime.now())                                  # same bar: no second attempt
    assert entered == ["INFY"]
    assert eng._calls[0][0] == "auto.intraday.enter"


def test_auto_goes_live_only_when_armed_and_never_retries_a_refused_live_order(eng):
    live = []
    eng.trade_cards = [_card("INFY", 85), _card("TCS", 70)]
    eng.kotak = type("B", (), {"live_orders_armed": True, "connected": True})(); eng.live_orders_armed = True
    eng.live_enter = lambda *a, **k: live.append(a[0]) or (False, "Model has not approved LIVE entry")
    eng.paper_enter = lambda *a, **k: pytest.fail("armed AUTO must not silently fall back to paper")
    eng.candles.metrics = lambda s: {"last_tick_age_s": 0.5}
    _prep(eng)
    eng._auto_intraday_step(datetime.now())
    assert live == ["INFY"] and eng._calls[0][0] == "auto.intraday.skip"


def test_auto_disengages_on_critical(eng):
    off = []
    eng.auto_off_fn = lambda why: off.append(why)
    eng.trade_cards = [_card("INFY", 85)]
    eng.kotak = type("B", (), {"live_orders_armed": True, "connected": True})(); eng.live_orders_armed = True
    eng.live_enter = lambda *a, **k: (True, "CRITICAL: protective stop failed")
    eng.candles.metrics = lambda s: {"last_tick_age_s": 0.5}
    _prep(eng)
    eng._auto_intraday_step(datetime.now())
    assert off and "CRITICAL" in off[0]


def test_stale_feed_blocks(eng):
    eng.trade_cards = [_card("INFY", 85)]
    eng.paper_enter = lambda *a, **k: pytest.fail("stale feed must not trade")
    _prep(eng)
    eng.last_tick_mono = __import__("time").monotonic() - 999
    eng._auto_intraday_step(datetime.now())
    assert eng._calls and eng._calls[0][0] == "auto.intraday.skip"


def test_armed_state_follows_the_bridge(eng):
    class B:
        live_orders_armed = True
    eng.kotak = B()
    eng.live_orders_armed = True
    assert eng.live_orders_armed is True
    eng.kotak.live_orders_armed = False          # e.g. reconnect reset the bridge
    assert eng.live_orders_armed is False        # engine must not claim armed
    eng.kotak = None
    assert eng.live_orders_armed is False
