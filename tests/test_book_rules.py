import numpy as np
import pandas as pd

from signals import book_rules as br


def _frame(n=300, drift=0.001, seed=1):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(drift, 0.01, n)))
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def test_indicators_and_playbook_run():
    f = br.add_indicators(_frame())
    assert f["adx"].between(0, 100).all()
    pb = br.playbook(f, {"stance": "NET_LONG"})
    assert pb["mode"] in ("TREND", "RANGE") and "exit_rules" in pb


def test_market_score_cash_in_downtrend():
    m = br.market_score(_frame(drift=-0.004))
    assert m["stance"].iloc[-1] == "CASH"


def test_position_size_caps():
    s = br.position_size(100000, 100, 95, risk_pct=0.75, max_pos_pct=6)
    assert s["shares"] == 60 and s["limited_by"] == "position_cap"
    assert br.position_size(100000, 100, 101)["shares"] == 0
    assert br.position_size(100000, 100, 98, open_risk_pct=7.0)["shares"] == 0


def test_exit_advice_stop_and_9d():
    f = br.add_indicators(_frame())
    assert br.exit_advice(f, 100, None, stop=1e9)["action"] == "EXIT"
    f.loc[f.index[-1], "close"] = f["sma9"].iloc[-1] * 0.98
    assert br.exit_advice(f, 50, None, stop=1.0, mode="TREND")["action"] == "EXIT"
