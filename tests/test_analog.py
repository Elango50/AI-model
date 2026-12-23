import numpy as np
import pandas as pd

from analog.engine import AnalogEngine, build_features, build_outcomes


def test_outcomes_have_no_lookahead_and_knn_runs():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(1)
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (400, 5)), axis=0), idx, list("ABCDE"))
    bench = close.mean(axis=1)
    f, o = build_features(close, bench), build_outcomes(close, h=5, cost=0.0)
    # outcome at t = close[t+6]/close[t+1]-1
    assert abs(o["ret"].iloc[10, 0] - (close.iloc[16, 0] / close.iloc[11, 0] - 1)) < 1e-12
    assert o["ret"].iloc[-3:].isna().all().all()
    X = f["r20"].iloc[250:300].values.reshape(-1, 1)
    r = o["ret"].iloc[250:300].values.reshape(-1)
    ok = np.isfinite(X[:, 0]) & np.isfinite(r)
    e = AnalogEngine(k=20).fit(X[ok], r[ok], r[ok], r[ok])
    p = e.predict(X[ok][:10])
    assert len(p) == 10 and p["pwin"].between(0, 1).all()
