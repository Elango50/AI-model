import numpy as np
import pandas as pd

from research import gap_model


def _fake(n=700, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=n)
    def ohlc(ret):
        c = 100 * np.exp(np.cumsum(ret)); o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, .005, n))
        return pd.DataFrame({"open": o, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
    d = {"NIFTY50": ohlc(rng.normal(0, .01, n))}
    for s in gap_model.SERIES:
        d[s] = ohlc(rng.normal(0, .01, n))
    return d


def test_inputs_are_strictly_before_the_open(monkeypatch):
    base = _fake()
    monkeypatch.setattr(gap_model, "load_daily", lambda _: {k: v.copy() for k, v in base.items()})
    X1 = gap_model.build_frame()
    changed = {k: v.copy() for k, v in base.items()}
    t = X1.index[400]
    for s in gap_model.SERIES:                       # perturb every global series ON day t (same-day, after the India open)
        changed[s].loc[t, ["open", "high", "low", "close"]] *= 1.2
    monkeypatch.setattr(gap_model, "load_daily", lambda _: changed)
    X2 = gap_model.build_frame()
    feats = [c for c in X1.columns if c != "gap"]
    pd.testing.assert_series_equal(X1.loc[t, feats], X2.loc[t, feats])          # features for day t unchanged: no look-ahead
    assert not np.isclose(X1.loc[X1.index[401], "SPX_ret1"], X2.loc[X1.index[401], "SPX_ret1"])  # next day does see it


def test_walk_forward_runs_and_is_out_of_sample(monkeypatch):
    monkeypatch.setattr(gap_model, "load_daily", lambda _: _fake(1500))
    pred, m = gap_model.walk_forward(first_test_year=2023)
    assert m["n"] > 200 and abs(m["oos_r2"]) < 0.2             # pure noise inputs -> no skill
