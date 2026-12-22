import pandas as pd

from execution import portfolio_risk as pr
from ops.store import Store
from research import tax
from signals import tradability


def test_advice_chain_detects_tampering(tmp_path):
    s = Store(tmp_path / "a.sqlite")
    assert s.append_advice("2026-12-21", "HAL", "AVOID", {"x": 1})
    assert not s.append_advice("2026-12-21", "HAL", "AVOID", {"x": 1})        # identical re-run not duplicated
    assert s.append_advice("2026-12-21", "HAL", "AVOID", {"x": 2})            # changed idea is a new record
    s.append_advice("2026-12-21", "LT", "WATCH_TRIGGER", {"y": 1})
    assert s.verify_advice() == {"ok": True, "records": 3, "broken_at_id": None}
    s.execute("UPDATE advice_record SET payload='{\"x\": 99}' WHERE id=1")
    assert s.verify_advice()["ok"] is False


def test_tax_estimate_stcg():
    rows = [{"net_pnl": 1000, "entry_px": 100, "exit_px": 110, "qty": 10, "exit_date": "2026-12-01"},
            {"net_pnl": -300, "entry_px": 100, "exit_px": 97, "qty": 10, "exit_date": "2027-01-10"},
            {"net_pnl": 500, "entry_px": 100, "exit_px": 105, "qty": 10, "exit_date": "2027-05-02"}]
    r = tax.estimate(rows)["by_fy"]
    assert r["FY2026-27"]["net_gain"] == 700 and round(r["FY2026-27"]["est_tax"], 2) == round(700 * 0.2 * 1.04, 2)
    assert r["FY2027-28"]["net_gain"] == 500
    assert tax.indian_fy(pd.Timestamp("2027-03-31").date()) == "FY2026-27"


def test_monthly_loss_lock_and_order_guard():
    card = {"symbol": "A", "sector": "IT", "close": 100.0, "plan": {"qty": 1, "entry_limit": 101.0, "stop_loss": 95.0}}
    lim = {"max_positions": 6, "max_per_sector": 2, "max_open_risk_pct": 3.0, "max_deployed_pct": 80.0, "drawdown_lock_pct": 50.0, "max_adv_participation_pct": 1.0}
    ok, why = pr.check(card, [], [], 100000, {}, lim, month_pnl=-7000)
    assert not ok and any("monthly loss" in w for w in why)
    ok, _ = pr.check(card, [], [], 100000, {}, lim, month_pnl=-1000)
    assert ok
    assert any("days old" in w for w in pr.order_guard(card, "2026-12-01", "PAPER", 0, "2026-12-20"))
    far = {**card, "plan": {**card["plan"], "entry_limit": 110.0}}
    assert any("above the reference close" in w for w in pr.order_guard(far, "2026-12-20", "LIVE", 0, "2026-12-20"))
    assert any("daily live-order cap" in w for w in pr.order_guard(card, "2026-12-20", "LIVE", 10, "2026-12-20"))
    assert pr.order_guard(card, "2026-12-20", "LIVE", 0, "2026-12-20") == []


def test_tradability_series_circuit_restricted():
    idx = pd.bdate_range(end="2026-12-21", periods=5)
    f = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": [100, 100, 100, 100, 100.0], "volume": 1e6}, index=idx)
    assert tradability.check("X", f, {"X": "EQ"}, set(), None, 10) == ([], [])
    v, _ = tradability.check("X", f, {"X": "BE"}, set(), None, 10)
    assert any("trade-for-trade" in x for x in v)
    v, _ = tradability.check("X", f, {}, {"X"}, None, 10)
    assert any("restricted list" in x for x in v)
    g = f.copy()
    g.iloc[-1, g.columns.get_loc("close")] = 110.0
    v, _ = tradability.check("X", g, {"X": "EQ"}, set(), None, 10)
    assert any("circuit" in x for x in v)
    _, n = tradability.check("X", f, {"X": "EQ"}, set(), 3, 10)
    assert any("ex-dividend" in x for x in n)
