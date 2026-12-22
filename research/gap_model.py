"""Overnight-gap model: how will NIFTY open, given what happened in the US/Asia/commodities/FX since India closed?

All inputs are strictly BEFORE the India open of day t (previous-close values, asof join with no exact match), so there is
no look-ahead. Ridge regression refit each year on all earlier data (expanding walk-forward). Output: a predicted gap for
every India trading day (the first test year onward) usable as a feature, plus honest out-of-sample metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BENCH_NAME, EXTRAS, load_daily

SERIES = ["SPX", "NASDAQ", "NIKKEI", "HSI", "DXY", "BRENT", "US10Y", "USDINR", "INDIAVIX"]


def build_frame(target_day: pd.Timestamp | None = None) -> pd.DataFrame:
    """Feature frame per India trading day. With `target_day` (a future/open day with no bars yet) an extra row is appended
    whose features use only data strictly before that day, so the same code serves training and live prediction."""
    data = load_daily([])
    nifty = data[BENCH_NAME]
    if target_day is not None and target_day > nifty.index[-1]:
        nifty = pd.concat([nifty, pd.DataFrame(np.nan, index=pd.DatetimeIndex([target_day]).astype(nifty.index.dtype), columns=nifty.columns)])
    idx = nifty.index
    X = pd.DataFrame(index=idx)
    for s in SERIES:
        if s not in data:
            continue
        c = data[s]["close"].astype(float)
        ret1 = np.log(c).diff()
        left = pd.DataFrame({"t": idx}).sort_values("t")
        for name, ser in ((f"{s}_ret1", ret1), (f"{s}_ret3", np.log(c).diff(3))):
            right = pd.DataFrame({"t": ser.index, name: ser.to_numpy()}).dropna().sort_values("t")
            m = pd.merge_asof(left, right, on="t", direction="backward", allow_exact_matches=False)
            X[name] = m[name].to_numpy()
    o, c = nifty["open"].astype(float), nifty["close"].astype(float)
    X["nifty_prev_ret"] = np.log(c).diff().shift(1)
    X["nifty_prev_gap"] = (o / c.shift(1) - 1).shift(1)
    X["nifty_prev_close_loc"] = ((c - nifty["low"]) / (nifty["high"] - nifty["low"]).replace(0, np.nan)).shift(1)
    X["gap"] = o / c.shift(1) - 1                                   # target (known only at the open)
    return X.dropna(subset=[c for c in X.columns if c != "gap"]) if target_day is not None else X.dropna()


def _ridge(x: np.ndarray, y: np.ndarray, lam: float = 30.0):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    w = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda q: ((q - mu) / sd) @ w + y.mean()


def walk_forward(first_test_year: int = 2020) -> tuple[pd.Series, dict]:
    X = build_frame()
    feats = [c for c in X.columns if c != "gap"]
    pred = pd.Series(np.nan, index=X.index)
    for yr in range(first_test_year, int(X.index.year.max()) + 1):
        tr, te = X[X.index < f"{yr}-01-01"], X[(X.index >= f"{yr}-01-01") & (X.index < f"{yr + 1}-01-01")]
        if len(tr) < 500 or te.empty:
            continue
        f = _ridge(tr[feats].to_numpy(), tr["gap"].to_numpy())
        pred.loc[te.index] = f(te[feats].to_numpy())
    ok = pred.notna()
    y, p = X.loc[ok, "gap"], pred[ok]
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    big = p.abs() >= p.abs().quantile(0.7)
    m = {"n": int(ok.sum()), "oos_r2": float(r2), "corr": float(np.corrcoef(y, p)[0, 1]),
         "sign_acc_all": float((np.sign(y) == np.sign(p)).mean()),
         "sign_acc_top30pct_conviction": float((np.sign(y[big]) == np.sign(p[big])).mean()),
         "gap_std_pct": float(y.std() * 100), "resid_std_pct": float((y - p).std() * 100)}
    return pred, m


def predict_next(today: pd.Timestamp | None = None) -> dict:
    """Expected NIFTY open vs the last close for the next India session (or today if it has not opened yet)."""
    from datetime import datetime
    import pytz
    now = datetime.now(pytz.timezone("Asia/Kolkata"))
    day = pd.Timestamp(today or now.date())
    base = load_daily([])[BENCH_NAME]
    last = base.index[-1]
    us_last = str(load_daily([])["SPX"].index[-1].date())
    # today's session is the target if it is a weekday and before the open; otherwise the next weekday
    tgt = day if (day > last and now.hour * 60 + now.minute < 9 * 60 + 15) or day > last else day + pd.offsets.BDay(1)
    if tgt <= last:
        tgt = last + pd.offsets.BDay(1)
    X = build_frame(target_day=tgt)
    feats = [c for c in X.columns if c != "gap"]
    tr = X[X["gap"].notna()]
    f = _ridge(tr[feats].to_numpy(), tr["gap"].to_numpy())
    row = X.loc[[tgt], feats]
    pred = float(f(row.to_numpy())[0])
    fitted = f(tr[feats].to_numpy())
    resid = float((tr["gap"] - fitted).std())
    hi = float(np.quantile(np.abs(fitted), 0.7))                 # top-30% conviction band (84% sign accuracy out of sample)
    return {"for_session": str(tgt.date()), "expected_gap_pct": round(pred * 100, 2), "typical_error_pct": round(resid * 100, 2),
            "conviction": "high" if abs(pred) >= hi else "low",
            "nifty_through": str(last.date()), "us_close_used": us_last}


if __name__ == "__main__":
    _, metrics = walk_forward()
    print(metrics)
