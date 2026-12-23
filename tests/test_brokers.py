import json
from datetime import datetime

import pytest

from execution import brokers
from execution.upstox_broker import UpstoxBroker, UpstoxError, _expiry_after
from feeds.broker_bridge import KotakNeoV3Bridge
from ops.store import Store


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b, self.text = status, body, json.dumps(body)

    def json(self):
        if self._b is None:
            raise ValueError
        return self._b


class FakeSession:
    def __init__(self):
        self.calls, self.queue = [], []

    def _next(self, method, url, kw):
        self.calls.append((method, url, kw))
        r = self.queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def post(self, url, **kw): return self._next("POST", url, kw)
    def get(self, url, **kw): return self._next("GET", url, kw)
    def delete(self, url, **kw): return self._next("DELETE", url, kw)


NOW = datetime(2026, 12, 23, 11, 0)


def mk(tmp_path, armed=True):
    s = FakeSession()
    b = UpstoxBroker(session=s, token_file=tmp_path / "t.json", instr_file=tmp_path / "i.json", now=lambda: NOW)
    b._token, b._expires = "tok", datetime(2026, 12, 24, 3, 30)
    b._instr = {"RELIANCE": {"key": "NSE_EQ|INE002A01018", "tick": 0.05}}
    b.live_orders_armed = armed
    return b, s


def test_interface_conformance():
    assert brokers.conforms(UpstoxBroker()) == []
    assert brokers.conforms(KotakNeoV3Bridge()) == []


def test_starts_disarmed_and_refuses_orders(tmp_path):
    b, s = mk(tmp_path, armed=False)
    with pytest.raises(RuntimeError, match="DISARMED"):
        b.place_cnc_limit("RELIANCE", "BUY", 1, 100.0)
    assert not s.calls
    assert b.arm_live_orders("wrong")[0] is False and b.arm_live_orders("ENABLE_LIVE_ORDERS")[0] is True


def test_place_limit_body_and_id(tmp_path):
    b, s = mk(tmp_path)
    s.queue.append(Resp(200, {"status": "success", "data": {"order_ids": ["123"]}}))
    r = b.place_cnc_limit("RELIANCE", "BUY", 3, 100.03, tag="x" * 60)
    m, url, kw = s.calls[0]
    assert url.endswith("/v3/order/place") and kw["json"]["product"] == "D" and kw["json"]["price"] == 100.05
    assert kw["json"]["instrument_token"] == "NSE_EQ|INE002A01018" and len(kw["json"]["tag"]) == 40
    assert r["order_id"] == "123"


def test_order_is_never_retried_on_failure(tmp_path):
    import requests
    b, s = mk(tmp_path)
    s.queue.append(requests.ConnectionError("boom"))
    with pytest.raises(UpstoxError, match="UNKNOWN"):
        b.place_cnc_limit("RELIANCE", "BUY", 1, 100.0)
    assert len(s.calls) == 1


def test_static_ip_and_expired_token_errors(tmp_path):
    b, s = mk(tmp_path)
    s.queue.append(Resp(403, {"status": "error", "errors": [{"error_code": "UDAPI1154", "message": "ip"}]}))
    with pytest.raises(UpstoxError, match="static IP"):
        b.place_cnc_limit("RELIANCE", "BUY", 1, 100.0)
    s.queue.append(Resp(401, {"status": "error", "errors": [{"error_code": "UDAPI100050", "message": "bad"}]}))
    b.live_orders_armed = True
    b._token = "tok"
    with pytest.raises(UpstoxError, match="expired"):
        b.place_cnc_limit("RELIANCE", "BUY", 1, 100.0)
    assert not b.connected


def test_order_status_mapping_and_unknown(tmp_path):
    b, s = mk(tmp_path)
    s.queue.append(Resp(200, {"status": "success", "data": {"status": "complete", "average_price": 101.5, "filled_quantity": 3, "pending_quantity": 0}}))
    st = b.order_status("1")
    assert st["status"] == "complete" and st["price"] == 101.5 and st["filled_quantity"] == 3
    s.queue.append(Resp(400, {"status": "error", "errors": [{"error_code": "UDAPI100010", "message": "nf"}]}))
    assert b.order_status("2")["status"] == "unknown"
    assert [UpstoxBroker.map_status(x) for x in ("trigger pending", "rejected", "cancelled after market order", "open")] == ["open", "rejected", "cancelled", "open"]


def test_cancel_final_state_returns_false(tmp_path):
    b, s = mk(tmp_path)
    s.queue.append(Resp(400, {"status": "error", "errors": [{"error_code": "UDAPI100040", "message": "done"}]}))
    assert b.cancel_order("9") is False


def test_login_state_check_and_token_expiry(tmp_path, monkeypatch):
    monkeypatch.setenv("UPSTOX_API_KEY", "k"); monkeypatch.setenv("UPSTOX_API_SECRET", "s")
    b, s = mk(tmp_path)
    url = b.login_url()
    assert "client_id=k" in url and "state=" in url
    with pytest.raises(UpstoxError, match="state"):
        b.complete_login("code", "forged")
    state = b._state
    s.queue.append(Resp(200, {"access_token": "newtok"}))
    b.complete_login("code", state)
    assert b._token == "newtok" and b._expires == datetime(2026, 12, 24, 3, 30)
    assert _expiry_after(datetime(2026, 12, 24, 1, 0)) == datetime(2026, 12, 24, 3, 30)
    assert "newtok" in (tmp_path / "t.json").read_text()


def test_broker_switch_refused_with_live_positions(tmp_path):
    st = Store(tmp_path / "s.db")
    assert brokers.get_choice(st) == "kotak"
    assert brokers.set_choice(st, "upstox")[0] is True and brokers.get_choice(st) == "upstox"
    st.execute("INSERT INTO swing_positions(symbol,mode,status,qty,entry_limit,stop,target,max_hold,signal_date,created) VALUES('X','LIVE','OPEN',1,1,1,1,1,'d','c')")
    ok, msg = brokers.set_choice(st, "kotak")
    assert not ok and "LIVE" in msg
    assert brokers.set_choice(st, "nope")[0] is False
