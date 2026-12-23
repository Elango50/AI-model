from datetime import datetime

import pandas as pd

from feeds import kotak_history


class FakeClient:
    def __init__(self): self.calls = 0
    def historical_data(self, neosymbol, interval, from_date, to_date):
        self.calls += 1
        if self.calls == 1:
            return {"stat": "Not_Ok", "errMsg": "429 too many"}
        ts = ["2026-12-21T09:15:00", "2026-12-21T09:20:00", "2026-12-21T15:30:00"]
        return {"data": {"candles": [[t, 10, 11, 9, 10.5, 100] for t in ts]}}


class FakeBridge:
    segment, sym2tok = "nse_cm", {"AAA": "1"}
    def __init__(self): self.client = FakeClient()
    _session_dead = staticmethod(lambda r: "1037" in str(r))
    _rate_limited = staticmethod(lambda r: "429" in str(r))


def test_history_backfill_retries_filters_session_and_saves(tmp_path, monkeypatch):
    import duckdb
    saved = []

    class Con:
        def register(self, n, df): saved.append(df)
        def unregister(self, n): pass
        def execute(self, q): pass
        def close(self): pass

    monkeypatch.setattr(kotak_history, "_connect", lambda: Con())
    monkeypatch.setattr(kotak_history, "bump_market_db_version", lambda: None)
    monkeypatch.setattr(kotak_history.time, "sleep", lambda s: None)
    r = kotak_history.run(FakeBridge(), ["AAA", "NOPE"], datetime(2026, 12, 22), 30, chunk_days=60)
    assert r["ok"] and r["rows"] == 2 and r["symbols_done"] == 1          # 15:30 bar (outside session) dropped, 429 retried
    assert list(saved[0]["candle_close_ist"])[0] == pd.Timestamp("2026-12-21 09:20")


def test_expired_session_aborts():
    b = FakeBridge()
    b.client.historical_data = lambda **k: {"stCode": "1037"}
    r = kotak_history.run(b, ["AAA"], datetime(2026, 12, 22), 30, pace=0)
    assert not r["ok"] and "expired" in r["error"]
