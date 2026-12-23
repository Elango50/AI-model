import numpy as np
import pandas as pd

from ops import scoreboard
from ops.store import Store
from research import trials


def _data(n=60, syms=15):
    idx = pd.bdate_range("2026-01-01", periods=n)
    rng = np.random.default_rng(0)
    out = {}
    for k in range(syms):
        c = 100 * np.cumprod(1 + rng.normal(0, .01, n))
        out[f"S{k}"] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * .99, "close": c, "volume": 1e6}, idx)
    return out, idx


def test_scoreboard_collecting_then_verdict(tmp_path):
    st = Store(tmp_path / "t.db")
    data, idx = _data()
    r = scoreboard.compute(st, data)
    assert r["status"].startswith("COLLECTING")
    for i in range(10, 30):
        st.execute("INSERT INTO suggestion_log(asof,symbol,decision,state,entry,stop,target,model_version,created,resolved,outcome,net_r)"
                   " VALUES(?,?,?,?,?,?,?,?,?,1,'TARGET',?)",
                   [str(idx[i].date()), f"S{i % 15}", "BUY", "BREAKOUT_TRIGGERED", 100, 95, 110, "v", "x", 1.0])
    r = scoreboard.compute(st, data, n_random=50)
    assert r["n"] == 20 and r["status"].startswith("COLLECTING 20/")   # below MIN_N never passes


def test_trial_ledger_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(trials, "LEDGER", tmp_path / "l.json")
    (tmp_path / "l.json").write_text("{}")
    trials.register("a", 5)
    trials.register("b", 7)
    assert trials.others("a") == 7 and trials.others("zzz") == 12
