import json
import time

import numpy as np
import pandas as pd
import pytest

from execution import modes
from execution.reconcile import reconcile_live
from execution.swing_book import SwingBook, evaluate_open
from ops import alerts, model_registry, outcomes
from ops.store import Store
from ops.sync import SyncManager
from research.backtest import simulate_symbol
from research.costs import CostModel


@pytest.fixture()
def store(tmp_path):
    s = Store(tmp_path / "ops.sqlite")
    yield s
    s.close()


def _bars(n=40, price=100.0):
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({"open": price, "high": price + 1, "low": price - 1, "close": price, "volume": 1e6, "atr14": 2.0}, index=idx)


def _card(sym="ABC", entry=102.0, stop=96.0, target=114.0, qty=10, decision="TAKE_AT_OPEN"):
    return {"symbol": sym, "decision": decision, "plan": {"qty": qty, "entry_limit": entry, "stop_loss": stop, "target": target, "time_stop_sessions": 10}}


ALLOW = lambda mode: (True, "")  # noqa: E731


# ---------------------------------------------------------------- paper fills must match the backtester
@pytest.mark.parametrize("shock", [None, ("stop", 8), ("gap", 8), ("target", 9)])
def test_paper_replay_matches_backtester(shock):
    f = _bars()
    if shock:
        kind, k = shock
        if kind == "stop":
            f.iloc[k, f.columns.get_loc("low")] = 90.0
        elif kind == "gap":
            f.iloc[k, [0, 1, 2, 3]] = [85.0, 86.0, 84.0, 85.0]
        else:
            f.iloc[k, f.columns.get_loc("high")] = 120.0
    cost = CostModel.cnc()
    e = np.zeros(len(f), bool); e[5] = True
    lvl = np.full(len(f), 98.0)           # structure stop = 98 - 0.5*2 = 97
    bt = simulate_symbol("X", f, e, None, stop_atr=2.0, rr=2.0, maxhold=10, cost=cost, level=lvl)[0]
    stop = 98.0 - 1.0
    target = 100.0 + 2.0 * (100.0 - stop)
    ev = evaluate_open(f, 5, 103.0, stop, target, 10, cost)
    assert ev["state"] == "CLOSED"
    assert ev["reason"] == bt["reason"]
    assert ev["exit_date"] == bt["exit_date"]
    assert ev["exit_px"] == pytest.approx(bt["exit"])
    assert ev["entry_px"] == pytest.approx(bt["entry"])


def test_paper_entry_cancelled_when_open_gaps_above_max_chase(store):
    f = _bars()
    f.iloc[6, [0, 1, 2, 3]] = [110.0, 111.0, 109.0, 110.0]
    book = SwingBook(store)
    ok, msg, pid = book.enter(_card(entry=102.0), str(f.index[5].date()), "PAPER", ALLOW)
    assert ok
    ev = book.process_paper({"ABC": f})
    row = store.query("SELECT * FROM swing_positions WHERE id=?", [pid])[0]
    assert row["status"] == "CANCELLED" and "max-chase" in row["note"] and ev


def test_paper_lifecycle_open_then_stop_with_charges(store):
    f = _bars()
    book = SwingBook(store)
    _, _, pid = book.enter(_card(entry=102.0, stop=96.0), str(f.index[5].date()), "PAPER", ALLOW)
    book.process_paper({"ABC": f.iloc[:8]})
    assert store.query("SELECT status FROM swing_positions")[0]["status"] == "OPEN"
    g = f.copy(); g.iloc[9, g.columns.get_loc("low")] = 90.0
    book.process_paper({"ABC": g.iloc[:12]})
    r = store.query("SELECT * FROM swing_positions")[0]
    assert r["status"] == "CLOSED" and r["exit_reason"] == "STOP" and r["net_pnl"] < 0 and r["charges"] > 0
    book.process_paper({"ABC": g.iloc[:12]})            # idempotent
    assert len(store.query("SELECT * FROM swing_positions")) == 1


def test_enter_guards(store):
    book = SwingBook(store, max_open=1)
    d = "2025-01-08"
    assert not book.enter(_card(decision="WATCH_TRIGGER"), d, "PAPER", ALLOW)[0]
    assert not book.enter(_card(qty=0), d, "PAPER", ALLOW)[0]
    assert book.enter(_card("AAA"), d, "PAPER", ALLOW)[0]
    assert not book.enter(_card("AAA"), d, "PAPER", ALLOW)[0]       # duplicate
    assert not book.enter(_card("BBB"), d, "PAPER", ALLOW)[0]       # capacity
    assert not book.enter(_card("CCC"), d, "PAPER", lambda m: (False, "blocked"))[0]


# ---------------------------------------------------------------- LIVE CNC state machine with a fake broker
class FakeBroker:
    def __init__(self):
        self.orders, self.n = {}, 0
        self.fail_sl = False

    def _new(self, **kw):
        self.n += 1
        self.orders[str(self.n)] = {"status": "open", "price": None, **kw}
        return {"order_id": str(self.n)}

    def place_cnc_limit(self, symbol, side, qty, price, *, amo, tag):
        return self._new(kind="limit", symbol=symbol, side=side, qty=qty, px=price, amo=amo)

    def place_cnc_sl(self, symbol, side, qty, trigger, price, *, tag):
        if self.fail_sl:
            raise RuntimeError("sl rejected")
        return self._new(kind="sl", symbol=symbol, side=side, qty=qty, px=trigger)

    def order_status(self, oid):
        o = self.orders.get(oid)
        return {"status": o["status"], "price": o["price"]} if o else {"status": "unknown", "price": None}

    def cancel_order(self, oid):
        if oid in self.orders and self.orders[oid]["status"] == "open":
            self.orders[oid]["status"] = "cancelled"
        return True


def test_live_flow_fill_protect_stop_fill(store):
    f, b = _bars(), FakeBroker()
    book = SwingBook(store)
    ok, _, pid = book.enter(_card(), str(f.index[5].date()), "LIVE", ALLOW, b)
    assert ok and b.orders["1"]["amo"] is True and b.orders["1"]["side"] == "BUY"
    book.sync_live(b, {"ABC": f.iloc[:6]}, "2025-01-08")         # only the signal bar exists: order still live -> pending
    assert store.query("SELECT status FROM swing_positions")[0]["status"] == "PENDING"
    data = {"ABC": f.iloc[:7]}
    b.orders["1"].update(status="complete", price=101.5)
    book.sync_live(b, data, "2025-01-09")
    r = store.query("SELECT * FROM swing_positions")[0]
    assert r["status"] == "OPEN" and r["entry_px"] == 101.5
    book.sync_live(b, data, "2025-01-09")                        # places the protective stop
    sl = store.query("SELECT broker_sl_id FROM swing_positions")[0]["broker_sl_id"]
    assert sl and b.orders[sl]["kind"] == "sl" and b.orders[sl]["side"] == "SELL"
    b.orders[sl].update(status="cancelled")                      # DAY stop expired overnight
    book.sync_live(b, data, "2025-01-10")
    assert store.query("SELECT broker_sl_id FROM swing_positions")[0]["broker_sl_id"] != sl     # re-placed
    new_sl = store.query("SELECT broker_sl_id FROM swing_positions")[0]["broker_sl_id"]
    b.orders[new_sl].update(status="complete", price=96.0)
    book.sync_live(b, data, "2025-01-11")
    r = store.query("SELECT * FROM swing_positions")[0]
    assert r["status"] == "CLOSED" and r["exit_reason"] == "STOP" and r["net_pnl"] < 0


def test_live_unfilled_after_entry_session_is_cancelled(store):
    f, b = _bars(), FakeBroker()
    book = SwingBook(store)
    book.enter(_card(), str(f.index[5].date()), "LIVE", ALLOW, b)
    book.sync_live(b, {"ABC": f.iloc[:7]}, "d")                   # entry session finished, never filled -> DAY order expired
    assert store.query("SELECT status FROM swing_positions")[0]["status"] == "CANCELLED" and b.orders["1"]["status"] == "cancelled"


def test_live_unprotected_alerts_and_exit_due_and_exit(store, monkeypatch):
    sent = []
    monkeypatch.setattr(alerts, "send", lambda kind, msg, **k: sent.append(kind) or True)
    f, b = _bars(), FakeBroker()
    book = SwingBook(store)
    book.enter(_card(), str(f.index[5].date()), "LIVE", ALLOW, b)
    b.orders["1"].update(status="complete", price=101.0)
    b.fail_sl = True
    ev = book.sync_live(b, {"ABC": f.iloc[:7]}, "d1")
    ev += book.sync_live(b, {"ABC": f.iloc[:7]}, "d1")
    assert any("UNPROTECTED" in e for e in ev) and any(k.startswith("swing_unprotected") for k in sent)
    b.fail_sl = False
    g = f.copy(); g.iloc[8, g.columns.get_loc("high")] = 130.0
    book.sync_live(b, {"ABC": g.iloc[:10]}, "d2")
    assert store.query("SELECT status, exit_due FROM swing_positions")[0] == {"status": "EXIT_DUE", "exit_due": "TARGET"}
    ok, msg = book.live_exit(1, b, 120.0)
    r = store.query("SELECT * FROM swing_positions")[0]
    assert ok and r["status"] == "EXITING" and b.orders[r["broker_exit_id"]]["side"] == "SELL"
    b.orders[r["broker_exit_id"]].update(status="complete", price=119.0)
    book.sync_live(b, {"ABC": g.iloc[:10]}, "d3")
    r = store.query("SELECT * FROM swing_positions")[0]
    assert r["status"] == "CLOSED" and r["net_pnl"] > 0


def test_live_exit_refuses_when_stop_cancel_unconfirmed(store):
    class Sticky(FakeBroker):
        def cancel_order(self, oid):
            return True                      # claims success but order stays open
    f, b = _bars(), Sticky()
    book = SwingBook(store)
    book.enter(_card(), str(f.index[5].date()), "LIVE", ALLOW, b)
    b.orders["1"].update(status="complete", price=101.0)
    book.sync_live(b, {"ABC": f.iloc[:7]}, "d1"); book.sync_live(b, {"ABC": f.iloc[:7]}, "d1")
    ok, msg = book.live_exit(1, b, 100.0)
    assert not ok and "double-sell" in msg


def test_reconcile_detects_mismatch_and_freezes(store, monkeypatch):
    monkeypatch.setattr(alerts, "send", lambda *a, **k: True)
    store.execute("INSERT INTO swing_positions(symbol,mode,status,qty,entry_limit,stop,target,max_hold,signal_date,created)"
                  " VALUES('ABC','LIVE','OPEN',10,1,1,1,10,'d','t')")
    assert reconcile_live(store, [{"displaySymbol": "ABC-EQ", "quantity": "10"}])["status"] == "OK"
    assert store.get("live_frozen") is False
    r = reconcile_live(store, [{"displaySymbol": "ABC", "quantity": "4"}, {"symbol": "ZZZ", "quantity": 5}])
    assert r["status"] == "MISMATCH" and store.get("live_frozen") is True and r["info"]


# ---------------------------------------------------------------- modes
def test_auto_requires_everything():
    assert modes.auto_blockers("swing", promoted=True, health="OK", data_fresh=True) == []
    b = modes.auto_blockers("swing", promoted=False, health="DEGRADED", data_fresh=False)
    assert len(b) == 3
    assert any("Kotak price feed" in x for x in modes.auto_blockers("intraday", promoted=False, health="INSUFFICIENT_DATA", data_fresh=True, live_feed=False))
    assert modes.auto_blockers("intraday", promoted=False, health="INSUFFICIENT_DATA", data_fresh=True, live_feed=True) == []


def test_set_mode_persists_only_when_allowed(store):
    ok, msg = modes.set_mode(store, "swing", "AUTO", promoted=False, health="OK", data_fresh=True)
    assert not ok and modes.get_mode(store, "swing") == "MANUAL"
    assert modes.set_mode(store, "swing", "AUTO", promoted=True, health="OK", data_fresh=True)[0]
    assert modes.get_mode(store, "swing") == "AUTO"


# ---------------------------------------------------------------- registry / health / drift
def test_registry_promotion_rules(tmp_path):
    good = {"mean_oos_auc": 0.65, "accepted_false_rate_pct": 26.0, "rejected_false_rate_pct": 47.0}
    f = tmp_path / "m.txt"; f.write_text("model")
    r1 = model_registry.register(f, good, tmp_path / "reg")
    assert r1["promoted"] and model_registry.current_champion(tmp_path / "reg")["version"] == r1["version"]
    time.sleep(1.1)
    worse = {**good, "mean_oos_auc": 0.60}
    r2 = model_registry.register(f, worse, tmp_path / "reg")
    assert not r2["promoted"] and model_registry.current_champion(tmp_path / "reg")["version"] == r1["version"]
    time.sleep(1.1)
    junk = {"mean_oos_auc": 0.52, "accepted_false_rate_pct": 40, "rejected_false_rate_pct": 41}
    assert not model_registry.register(f, junk, tmp_path / "reg")["promoted"]


def test_psi_detects_shift_not_noise():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 1, 5000))
    assert outcomes.psi(base, pd.Series(rng.normal(0, 1, 1000))) < 0.1
    assert outcomes.psi(base, pd.Series(rng.normal(1.5, 1, 1000))) > 0.25


def test_health_insufficient_then_ok_then_degraded(store):
    today = pd.Timestamp("2026-01-10").to_pydatetime()
    assert outcomes.model_health(store, 0.35, "2026-01-09", today)["status"] == "INSUFFICIENT_DATA"
    assert outcomes.model_health(store, 0.35, "2025-12-01", today)["status"] == "STALE"
    rng = np.random.default_rng(1)
    for i in range(60):                                  # a model that ranks well: false breakouts get high p
        false = int(i % 2 == 0)
        p = 0.6 + 0.2 * rng.random() if false else 0.1 + 0.2 * rng.random()
        store.execute("INSERT INTO suggestion_log(asof,symbol,decision,state,p_false,level,entry,stop,target,created,false_bo)"
                      " VALUES(?,?,?,?,?,?,?,?,?,?,?)", [f"2025-01-{i+1:02d}", f"S{i}", "TAKE_AT_OPEN", "BREAKOUT_TRIGGERED", p, 1, 1, 1, 1, "t", false])
    assert outcomes.model_health(store, 0.35, "2026-01-09", today)["status"] == "OK"
    store.execute("UPDATE suggestion_log SET p_false = 1.0 - p_false")      # model inverted -> useless live
    h = outcomes.model_health(store, 0.35, "2026-01-09", today)
    assert h["status"] == "DEGRADED" and h["live_auc"] < 0.5


def test_resolve_marks_false_breakout_and_outcome(store):
    f = _bars(30)
    f.iloc[7, f.columns.get_loc("close")] = 97.0          # closes back below level 99 within 3 days -> false breakout
    store.execute("INSERT INTO suggestion_log(asof,symbol,decision,state,p_false,level,entry,stop,target,created)"
                  " VALUES(?,?,?,?,?,?,?,?,?,?)", [str(f.index[5].date()), "ABC", "TAKE_AT_OPEN", "BREAKOUT_TRIGGERED", 0.2, 99.0, 103.0, 96.0, 114.0, "t"])
    assert outcomes.resolve(store, {"ABC": f}) == 1
    r = store.query("SELECT * FROM suggestion_log")[0]
    assert r["resolved"] == 1 and r["false_bo"] == 1 and r["outcome"] in ("TIME", "STOP", "TARGET", "GAP_STOP", "NO_FILL_GAP")


# ---------------------------------------------------------------- sync + alerts
def test_sync_runs_steps_isolates_failure_and_is_single_flight(store):
    gate = {"go": False}
    def slow(o):
        while not gate["go"]:
            time.sleep(0.01)
        return "slow ok"
    def boom(o):
        raise ValueError("nope")
    steps = [("a", slow, lambda o: True), ("b", boom, lambda o: True), ("c", lambda o: "c ok", lambda o: True), ("d", lambda o: "x", lambda o: o.get("d", False))]
    m = SyncManager(store, steps)
    assert m.start({})[0]
    assert not m.start({})[0]                              # overlap refused
    gate["go"] = True
    for _ in range(200):
        if not m.status()["running"]:
            break
        time.sleep(0.02)
    s = m.status()
    assert [x["status"] for x in s["steps"]] == ["ok", "failed", "ok"] and s["ok"] is False   # optional step d skipped
    assert store.query("SELECT ok FROM sync_runs")[0]["ok"] == 0


def test_alert_throttle(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    calls = []
    class R: ok = True
    monkeypatch.setattr(alerts.requests, "post", lambda *a, **k: calls.append(k["json"]["text"]) or R())
    alerts._last.clear()
    assert alerts.send("k1", "first", min_interval=60)
    assert not alerts.send("k1", "again", min_interval=60) and len(calls) == 1


# ---------------------------------------------------------------- API security
def test_api_requires_token_and_blocks_foreign_host_and_origin():
    from fastapi.testclient import TestClient
    from app.main import API_TOKEN, app
    c = TestClient(app)
    assert c.post("/api/live/arm", json={"confirm_phrase": "x"}).status_code == 401
    assert c.post("/api/live/arm", json={"confirm_phrase": "x"}, headers={"X-API-Token": "wrong"}).status_code == 401
    assert c.post("/api/mode/swing", json={"mode": "AUTO"}, headers={"X-API-Token": API_TOKEN, "Origin": "http://evil.com"}).status_code == 403
    assert c.get("/api/health", headers={"Host": "evil.com"}).status_code == 403
    r = c.post("/api/mode/swing", json={"mode": "AUTO"}, headers={"X-API-Token": API_TOKEN})
    assert r.status_code == 409 and "AUTO refused" in r.json()["detail"]          # authenticated but gated
    page = c.get("/").text
    assert API_TOKEN in page and "__API_TOKEN__" not in page
    with pytest.raises(Exception):
        with c.websocket_connect("/ws/cockpit"):
            pass
    assert "cockpit_live_orders_armed" in c.get("/api/metrics").text


import pytest


@pytest.fixture(autouse=True)
def _old_bars_are_not_stale(monkeypatch):
    """These tests replay 2025 bars; the staleness guard is covered in test_compliance."""
    from execution import portfolio_risk
    real = portfolio_risk.profile()
    monkeypatch.setattr(portfolio_risk, "profile", lambda: {**real, "max_card_age_days": 1e9})
