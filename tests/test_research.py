import numpy as np
import pandas as pd

from research.backtest import simulate_symbol
from research.costs import CostModel
from research.validation import deflated_sharpe, pbo_cscv, walk_forward


def _frame(n=40, price=100.0):
    idx = pd.bdate_range("2024-01-01", periods=n)
    df = pd.DataFrame({"open": price, "high": price + 1, "low": price - 1, "close": price,
                       "volume": 1e6, "atr14": 2.0}, index=idx)
    return df


def test_entry_uses_next_open_not_signal_close():
    f = _frame()
    f.loc[f.index[6], "open"] = 110.0  # next-day open differs from signal-day close
    e = np.zeros(len(f), bool); e[5] = True
    t = simulate_symbol("X", f, e, None, stop_atr=2.0, rr=None, maxhold=3, cost=CostModel.cnc())
    assert t and t[0]["entry_date"] == f.index[6] and t[0]["entry"] > 110.0


def test_gap_down_fills_at_open_not_stop():
    f = _frame()
    f.loc[f.index[8], ["open", "high", "low", "close"]] = [80.0, 81.0, 79.0, 80.0]
    e = np.zeros(len(f), bool); e[5] = True
    t = simulate_symbol("X", f, e, None, stop_atr=2.0, rr=None, maxhold=5, cost=CostModel.cnc())
    assert t[0]["reason"] == "GAP_STOP" and t[0]["exit"] < 85.0


def test_stop_wins_when_stop_and_target_same_bar():
    f = _frame()
    f.loc[f.index[7], ["high", "low"]] = [130.0, 90.0]
    e = np.zeros(len(f), bool); e[5] = True
    t = simulate_symbol("X", f, e, None, stop_atr=2.0, rr=2.0, maxhold=5, cost=CostModel.cnc())
    assert t[0]["reason"] == "STOP"


def test_costs_positive_and_cnc_exceeds_mis():
    assert CostModel.cnc().total_fraction() > CostModel.mis().total_fraction() > 0


def test_dsr_noise_is_not_significant_and_signal_is():
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(0, 0.01, 1500))
    sig = pd.Series(rng.normal(0.002, 0.01, 1500))
    assert deflated_sharpe(noise, 30, 1e-4) < 0.9
    assert deflated_sharpe(sig, 30, 1e-4) > 0.9


def test_pbo_calibrated_on_noise_and_low_with_real_skill():
    vals = [pbo_cscv(pd.DataFrame(np.random.default_rng(s).normal(0, 0.01, (600, 12)))) for s in range(30)]
    assert 0.3 < float(np.mean(vals)) < 0.7  # ~0.5 for noise on average (single draws are highly variable)
    m = np.random.default_rng(5).normal(0, 0.01, (600, 12))
    m[:, 0] += 0.003
    assert pbo_cscv(pd.DataFrame(m)) < 0.2


def test_walk_forward_never_trains_on_test_period():
    d = pd.bdate_range("2016-01-01", "2024-12-31")
    tr = pd.DataFrame({"entry_date": d, "exit_date": d + pd.Timedelta(days=5), "net_ret": 0.01, "stop_pct": 0.05})
    oos, folds = walk_forward({"a": tr}, d[0], d[-1])
    assert folds and (oos["entry_date"] >= pd.Timestamp(folds[0]["test_from"])).all()


def test_load_daily_keeps_global_context_series(tmp_path):
    from research.data import _con, load_daily
    db = tmp_path / "r.duckdb"
    con = _con(db)
    for sym in ("NIFTY50", "SPX", "INDIAVIX", "ABC", "OTHER"):
        con.execute("INSERT INTO daily_bars VALUES (?, '2024-01-01', 1, 1, 1, 1, 1)", [sym])
    con.close()
    got = load_daily(["ABC"], db_path=db)
    assert {"NIFTY50", "SPX", "INDIAVIX", "ABC"} <= set(got) and "OTHER" not in got


def test_context_veto_and_keyword_scoring():
    from signals.context import _score_text, veto_reasons
    assert _score_text("Company wins record contract")[0] > 0
    assert _score_text("SEBI order and fraud probe")[1] is True
    assert veto_reasons({"earnings_in_days": 2, "next_earnings": "x"}) and not veto_reasons({"earnings_in_days": 9})
    assert veto_reasons({"severe_news": True})


def test_event_features_match_between_training_and_live_shape():
    from research.false_breakout import FEATURES, event_features
    from research.strategies import prepare
    rng = np.random.default_rng(3)
    n = 400
    idx = pd.bdate_range("2023-01-01", periods=n)
    c = 100 + np.cumsum(rng.normal(0.1, 1, n))
    df = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1e7}, index=idx)
    f = prepare(df, df["close"], None)
    ev = event_features(f, np.array([n - 1]))
    extra = {"breadth50", "recent_false_rate"}
    assert set(FEATURES) - extra <= set(ev.columns)


def test_asof_alignment_survives_a_missing_benchmark_day():
    import pandas as pd
    from signals import swing_suggest as ss
    from research.data import BENCH_NAME
    idx = pd.bdate_range("2026-12-14", periods=6)          # 14..21
    def frame(ix): return pd.DataFrame({"close": 1.0}, index=ix)
    data = {BENCH_NAME: frame(idx[:5])}                     # benchmark lacks the last day
    for i in range(10):
        data[f"S{i}"] = frame(idx if i < 8 else idx[:5])    # most stocks have the extra stale day
    note = ss._align_asof(data, {BENCH_NAME})
    assert data["S0"].index[-1] == idx[4] and data[BENCH_NAME].index[-1] == idx[4]
    assert note and "data gap" in note
