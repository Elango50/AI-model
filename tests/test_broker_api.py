from fastapi.testclient import TestClient

from app.main import app, store, upstox
from app.security import get_token

c = TestClient(app, base_url="http://127.0.0.1:8000")
H = {"X-API-Token": get_token(), "Origin": "http://127.0.0.1:8000"}


def test_broker_status_and_ui_controls():
    r = c.get("/api/broker").json()
    assert r["swing_broker"] in ("kotak", "upstox") and r["upstox"]["live_orders_armed"] is False
    html = c.get("/").text
    assert 'id="brokerSel"' in html and "/api/upstox/login_url" in html


def test_select_requires_token_and_valid_name(monkeypatch):
    assert c.post("/api/broker/select", json={"name": "upstox"}).status_code in (401, 403)
    assert c.post("/api/broker/select", json={"name": "nope"}, headers=H).status_code == 409


def test_upstox_arm_refused_when_not_connected_and_callback_rejects_forged_state():
    upstox.logout()
    r = c.post("/api/upstox/arm", json={"confirm_phrase": "ENABLE_LIVE_ORDERS"}, headers=H)
    assert r.status_code == 400 and not upstox.live_orders_armed
    assert c.get("/api/upstox/callback?code=x&state=forged").status_code == 400
