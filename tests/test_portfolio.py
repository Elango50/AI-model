import numpy as np
import pandas as pd

from execution import portfolio_risk as pr
from ops import backup
from ops.store import Store
from research import dq

SEC = {"A": "BANK", "B": "BANK", "C": "BANK", "D": "IT"}
LIM = {"max_positions": 3, "max_per_sector": 2, "max_open_risk_pct": 1.0, "max_deployed_pct": 50.0, "drawdown_lock_pct": 5.0, "max_adv_participation_pct": 1.0}


def pos(sym, qty=10, entry=100.0, stop=95.0):
    return {"symbol": sym, "qty": qty, "entry_limit": entry, "stop": stop}


def card(sym, qty=10, entry=100.0, stop=95.0):
    return {"symbol": sym, "sector": SEC.get(sym, "OTHER"), "plan": {"qty": qty, "entry_limit": entry, "stop_loss": stop}}


def test_sector_cap():
    ok, why = pr.check(card("C"), [pos("A"), pos("B")], [], 100000, SEC, LIM)
    assert not ok and any("sector cap" in w for w in why)


def test_heat_cap():
    # two positions already carry 0.5% each = 1.0% heat; any more breaches
    ok, why = pr.check(card("D"), [pos("A"), pos("X")], [], 10000, SEC, LIM)
    assert not ok and any("heat" in w for w in why)


def test_max_positions_and_ok_path():
    ok, why = pr.check(card("D", qty=1), [pos("A", 1), pos("B", 1), pos("X", 1)], [], 1_000_000, SEC, LIM)
    assert not ok and any("max positions" in w for w in why)
    ok, why = pr.check(card("D", qty=1), [pos("A", 1)], [], 1_000_000, SEC, LIM)
    assert ok and not why


def test_drawdown_lock():
    assert pr.drawdown_pct([1000, -2000, -1500], 100000) == 3.5
    ok, why = pr.check(card("D", qty=1), [], [2000, -4000, -3500], 100000, SEC, LIM)
    assert not ok and any("drawdown lock" in w for w in why)


def _bars(n=320, last=None):
    idx = pd.bdate_range(end=last or pd.Timestamp("2026-12-21"), periods=n)
    c = 100 + np.cumsum(np.random.default_rng(0).normal(0, 0.5, n))
    return pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e6}, index=idx)


def test_dq_clean_and_failures():
    asof = pd.Timestamp("2026-12-21")
    assert dq.check_symbol(_bars(), asof) == []
    assert any("stale" in x for x in dq.check_symbol(_bars(last=pd.Timestamp("2026-12-01")), asof))
    d = _bars()
    d.iloc[-100:, :4] *= 0.5                       # unadjusted 2:1 split
    assert any("unadjusted" in x for x in dq.check_symbol(d, asof))
    r = dq.check_all({"A": _bars(), "B": d, "NIFTY50": _bars()}, {"NIFTY50"})
    assert r["failed"] == 1 and r["exclude"] == ["B"]


def test_audit_and_backup(tmp_path):
    s = Store(tmp_path / "t.sqlite")
    s.audit("x.y", "detail", ok=False)
    rows = s.query("SELECT action, ok FROM audit_log")
    assert rows == [{"action": "x.y", "ok": 0}]
    name = backup.snapshot(s, tmp_path / "bk", keep=2)
    assert (tmp_path / "bk" / name).exists()
