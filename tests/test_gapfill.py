import pandas as pd

from research import gapfill
from research.data import BENCH_NAME, _con


def _market(path, rows):
    import duckdb
    c = duckdb.connect(str(path))
    c.execute("""CREATE TABLE bars_5m (trade_date VARCHAR, candle_close_ist TIMESTAMP, symbol VARCHAR, open DOUBLE, high DOUBLE,
                 low DOUBLE, close DOUBLE, volume DOUBLE, source VARCHAR, PRIMARY KEY (candle_close_ist, symbol))""")
    c.executemany("INSERT INTO bars_5m VALUES (?,?,?,?,?,?,?,?,?)", rows)
    c.close()


def _day(sym, day, px, n=75):
    base = pd.Timestamp(day + " 09:20")
    return [(day, base + pd.Timedelta(minutes=5 * i), sym, px + i, px + i + 2, px + i - 2, px + i + 1, 10.0, "t") for i in range(n)]


def test_fills_missing_stock_and_index_days_without_overwrite(tmp_path, monkeypatch):
    mdb, rdb = tmp_path / "m.duckdb", tmp_path / "r.duckdb"
    _market(mdb, _day("AAA", "2026-12-21", 100) + _day("AAA", "2026-12-22", 110) + _day("AAA", "2026-12-23", 120, n=20))
    con = _con(rdb)
    con.execute("INSERT INTO daily_bars VALUES ('AAA','2026-12-21',1,2,0.5,1.5,5), ('%s','2026-12-21',1,2,0.5,1.5,5)" % BENCH_NAME)
    con.close()
    monkeypatch.setattr(gapfill.corp_actions, "split_map", lambda s: {})
    idx = pd.DataFrame(_day(BENCH_NAME, "2026-12-22", 25000), columns=["trade_date", "ts", "s", "open", "high", "low", "close", "volume", "src"])
    r = gapfill.fill_gaps(db_path=rdb, market_path=mdb, index_fetcher=lambda: idx)
    assert r["stocks_filled"] == 1 and r["index_filled"] == 1 and r["dates"] == ["2026-12-22"]   # partial 23 Dec skipped
    con = _con(rdb)
    got = con.execute("SELECT symbol, d, open, close, volume FROM daily_bars WHERE d='2026-12-22' ORDER BY symbol").fetchall()
    old = con.execute("SELECT close FROM daily_bars WHERE symbol='AAA' AND d='2026-12-21'").fetchone()[0]
    con.close()
    assert [g[0] for g in got] == ["AAA", BENCH_NAME] and got[0][2] == 110 and got[0][4] == 750.0 and old == 1.5
    assert gapfill.fill_gaps(db_path=rdb, market_path=mdb, index_fetcher=lambda: idx)["stocks_filled"] == 0   # idempotent


def test_prefill_split_dates_are_scaled(tmp_path, monkeypatch):
    mdb, rdb = tmp_path / "m.duckdb", tmp_path / "r.duckdb"
    _market(mdb, _day("BBB", "2026-12-22", 1000))
    con = _con(rdb); con.execute("INSERT INTO daily_bars VALUES ('BBB','2026-12-18',1,2,0.5,1.5,5)"); con.close()
    monkeypatch.setattr(gapfill.corp_actions, "split_map", lambda s: {"2026-12-23": 5.0})
    gapfill.fill_gaps(db_path=rdb, market_path=mdb, index_fetcher=lambda: pd.DataFrame())
    con = _con(rdb); o, v = con.execute("SELECT open, volume FROM daily_bars WHERE symbol='BBB' AND d='2026-12-22'").fetchone(); con.close()
    assert o == 200.0 and v == 3750.0
