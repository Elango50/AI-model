import pytest
from fastapi.testclient import TestClient

from app.main import app

c = TestClient(app)


def test_chart_intraday_aggregation_and_ist_axis():
    r = c.get("/api/chart/INFY?tf=15m&days=3")
    assert r.status_code == 200
    j = r.json()
    assert j["candles"], "history candles expected from market_data.duckdb"
    k = j["candles"][0]
    assert k["high"] >= max(k["open"], k["close"]) and k["low"] <= min(k["open"], k["close"])
    t = [x["time"] for x in j["candles"]]
    assert t == sorted(t) and len(set(t)) == len(t)
    from datetime import datetime, timezone
    first = datetime.fromtimestamp(t[0], tz=timezone.utc)
    assert (first.hour, first.minute) == (9, 15)                 # axis shows IST wall time; session opens 09:15


def test_chart_daily_weekly_and_errors():
    d = c.get("/api/chart/INFY?tf=1D").json()
    assert len(d["candles"]) > 200 and isinstance(d["candles"][0]["time"], str)
    w = c.get("/api/chart/INFY?tf=1W").json()
    assert 0 < len(w["candles"]) < len(d["candles"])
    assert c.get("/api/chart/NOPE?tf=5m").status_code == 404
    assert c.get("/api/chart/INFY?tf=7m").status_code == 400
    assert c.get("/api/chart/NIFTY50?tf=5m").status_code == 400
    assert c.get("/api/chart/NIFTY50?tf=1D").status_code == 200


def test_watchlist_and_quote():
    w = c.get("/api/watchlist").json()
    assert len(w["rows"]) >= 95 and {"symbol", "ltp", "chg_pct", "idea", "swing"} <= set(w["rows"][0])
    assert any(r["ltp"] for r in w["rows"])
    q = c.get("/api/quote/INFY").json()
    assert q["symbol"] == "INFY" and q.get("hi52") and q.get("ltp")


def test_terminal_page_assets_are_wired():
    html = c.get("/").text
    assert 'id="pgTerminal"' in html and "/static/terminal.js" in html and "/static/vendor/lightweight-charts.js" in html
    assert c.get("/static/terminal.js").status_code == 200 and c.get("/static/terminal.css").status_code == 200
    assert c.get("/static/vendor/lightweight-charts.js").status_code == 200


def test_split_adjustment_makes_history_continuous():
    import pandas as pd
    from app import charts
    assert charts.split_factor(11300, 2830) == 4.0 and charts.split_factor(100, 97) == 1.0 and charts.split_factor(100, 62) == 1.0
    rows = []
    for day, base in (("2026-12-22", 11300.0), ("2026-12-23", 2830.0)):
        for i in range(3):
            ts = pd.Timestamp(day + " 09:15") + pd.Timedelta(minutes=5 * i)
            rows.append({"ts": ts, "trade_date": day, "open": base, "high": base * 1.01, "low": base * .99, "close": base, "volume": 100.0})
    out = charts.adjust_splits(pd.DataFrame(rows))
    assert abs(out[out.trade_date == "2026-12-22"]["close"].iloc[-1] - 2825.0) < 1e-6
    assert out[out.trade_date == "2026-12-22"]["volume"].iloc[0] == 400.0
