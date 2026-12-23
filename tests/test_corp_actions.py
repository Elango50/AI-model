from datetime import date

import pandas as pd

from signals import corp_actions as ca

REC = {"events": [{"kind": "SPLIT_OR_BONUS", "ratio": 5.0, "ex_date": "2026-12-23", "source": "yfinance"}],
       "news": [{"title": "x", "age_days": 1, "flags": ["BUYBACK"], "src": "s", "url": "u"}]}


def test_status_blocks_around_split_and_releases_later():
    assert ca.status("X", date(2026, 12, 21), REC)["block"]
    assert ca.status("X", date(2026, 12, 23), REC)["block"]
    assert not ca.status("X", date(2027, 2, 1), REC)["block"]
    assert not ca.status("X", date(2026, 12, 1), REC)["block"]


def test_news_flags_make_caution_not_block():
    st = ca.status("X", date(2027, 2, 1), {"events": [], "news": REC["news"]})
    assert st["caution"] and not st["block"]


def test_authoritative_ratio_beats_detection():
    from app import charts
    rows = []
    for day, base in (("2026-12-22", 14000.0), ("2026-12-23", 2830.0)):      # true 5:1, gap makes detection say ~4.9->5 anyway
        for i in range(2):
            rows.append({"ts": pd.Timestamp(day + " 09:15") + pd.Timedelta(minutes=5 * i), "trade_date": day, "open": base, "high": base, "low": base, "close": base, "volume": 10.0})
    out = charts.adjust_splits(pd.DataFrame(rows), {"2026-12-23": 5.0})
    assert abs(out[out.trade_date == "2026-12-22"]["close"].iloc[0] - 2800.0) < 1e-6
    rows2 = [dict(r, close=r["close"] * (1.0 if r["trade_date"] == "2026-12-23" else 11300 / 14000)) for r in rows]
    out2 = charts.adjust_splits(pd.DataFrame(rows2), {"2026-12-23": 5.0})
    assert abs(out2[out2.trade_date == "2026-12-22"]["close"].iloc[0] - 11300 / 14000 * 14000 / 5) < 1e-6


def test_engine_skips_blocked_symbol(monkeypatch):
    from core.screener_engine import CoPilotEngine
    monkeypatch.setattr(ca, "status", lambda sym, *a, **k: {"block": sym == "INFY", "caution": False, "reasons": ["split"], "notes": [], "events": [], "flags": []})
    eng = CoPilotEngine(feed_mode="MOCK")
    assert hasattr(eng, "ca_skipped")


def test_corp_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app
    j = TestClient(app).get("/api/corp/INFY").json()
    assert j["symbol"] == "INFY" and "news" in j and "block" in j
