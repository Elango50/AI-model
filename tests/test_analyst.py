import pytest

from analyst import agent
from core.config import OllamaConfig


def facts(**kw):
    f = {"symbol": "ABC", "decision": "TAKE_AT_OPEN", "state": "BREAKOUT_TRIGGERED", "quantity": 5, "net_rr_after_cost": 2.0,
         "entry_limit": 100.0, "stop_loss": 96.0, "target": 108.0, "risk_inr": 20.0, "stop_distance_pct": 4.0}
    f.update(kw)
    return f


EV0 = {"promoted": False, "scoreboard_status": "COLLECTING 0/100"}


def test_verdict_is_never_bullish_without_evidence():
    assert agent.decide(facts(), EV0)[0] == "PAPER_ONLY"
    assert agent.decide(facts(decision="AVOID"), {"promoted": True, "scoreboard_status": "BEATS_BASELINES"})[0] == "SKIP"
    assert agent.decide(facts(quantity=0), EV0)[0] == "SKIP"
    assert agent.decide(facts(net_rr_after_cost=1.0), EV0)[0] == "SKIP"
    assert agent.decide(facts(net_rr_after_cost=1.3), EV0)[0] == "WATCH"
    assert agent.decide(facts(decision="WATCH_TRIGGER"), EV0)[0] == "WATCH"
    # ELIGIBLE only with BOTH promotion and a passing forward scoreboard
    assert agent.decide(facts(), {"promoted": True, "scoreboard_status": "COLLECTING 3/100"})[0] == "PAPER_ONLY"
    assert agent.decide(facts(), {"promoted": True, "scoreboard_status": "BEATS_BASELINES"})[0] == "ELIGIBLE"


def test_number_validator_catches_invented_figures():
    f = facts(all_members_10d_mean_net_pct=0.04, own_worst_1d_move_pct=-6.8)
    assert agent.numbers_ok("Costs are about INR 20 and worst day was -6.8%, stop 4.0% below.", f, []) == []
    assert agent.numbers_ok("Expect a 35% gain.", f, []) == ["35"]
    assert agent.FORBIDDEN.search("This is guaranteed to rise")
    assert agent.FORBIDDEN.search("a sure-shot winner") and agent.FORBIDDEN.search("it will rally")


def test_llm_output_rejected_when_it_invents_numbers(monkeypatch):
    card = {"symbol": "ABC", "decision": "TAKE_AT_OPEN", "state": "BREAKOUT_TRIGGERED", "close": 99.0, "momentum_score": 50,
            "plan": {"entry_limit": 100, "stop_loss": 96, "target": 108, "qty": 5, "risk_inr": 20, "est_cost_inr": 10, "net_rr_after_cost": 2.0, "time_stop_sessions": 10}}
    monkeypatch.setattr(agent.tools, "base_rates", lambda: {"all_members_10d_mean_net_pct": 0.04})
    monkeypatch.setattr(agent.tools, "stock_history", lambda s: {})
    monkeypatch.setattr(agent.tools, "analog_spread", lambda s: {})
    monkeypatch.setattr(agent.tools, "retrieve", lambda q, k=1: [{"id": "K1", "source": "s", "locator": "l", "claim_type": "c", "snippet": "x"}])
    cfg = OllamaConfig(enabled=True)
    monkeypatch.setattr(agent, "llm_words", lambda *a, **k: {"summary": "This should return 42% quickly.", "risks": [], "what_would_change": [], "cites": ["K1"]})
    r = agent.explain(card, None, EV0, cfg)
    assert not r["llm_used"] and "rejected" in r["llm_note"] and r["verdict"] == "PAPER_ONLY"
    monkeypatch.setattr(agent, "llm_words", lambda *a, **k: {"summary": "Stop is 4.0% below entry; risk about 20 rupees.", "risks": [], "what_would_change": [], "cites": ["K1"]})
    r = agent.explain(card, None, EV0, cfg)
    assert r["llm_used"] and r["advisory_only"]
    monkeypatch.setattr(agent, "llm_words", lambda *a, **k: None)
    assert "unavailable" in agent.explain(card, None, EV0, cfg)["llm_note"]


def test_api_endpoints_without_llm():
    from fastapi.testclient import TestClient
    from app.main import app
    from signals import swing_suggest
    c = TestClient(app, base_url="http://127.0.0.1:8000")
    if not swing_suggest.OUT_JSON.exists():
        pytest.skip("no suggestions file")
    import json
    d = json.loads(swing_suggest.OUT_JSON.read_text(encoding="utf-8"))
    sym = (d["suggestions"] + d["avoid"])[0]["symbol"]
    r = c.get(f"/api/analyst/{sym}?llm=false")
    assert r.status_code == 200
    j = r.json()
    assert j["advisory_only"] and j["verdict"] in ("SKIP", "WATCH", "PAPER_ONLY", "ELIGIBLE") and not j["llm_used"]
    assert j["verdict"] != "ELIGIBLE"          # nothing is promoted, so the analyst can never be more bullish than PAPER_ONLY
    assert c.get("/api/analyst/NOSUCH?llm=false").status_code == 404
    b = c.get("/api/baseline").json()
    assert b["stocks"] > 50 and "advice" in b
    assert "status" in c.get("/api/scoreboard").json()
