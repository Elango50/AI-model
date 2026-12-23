"""Situation features, forward outcomes and a kNN analog predictor (pure numpy, no look-ahead).

Features use only closes up to day t. Outcomes: enter at close t+1 (one-day lag), hold H days, net of round-trip cost.
Everything is scale-free (volatility-normalised) so a Rs 200 stock and a Rs 5000 stock are comparable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 10
COST = 0.004
FEATURES = ["r5", "r20", "r60", "r120", "dist50", "dist200", "hi252", "dd60", "volratio", "rs60", "mkt_trend", "mkt_r20"]


def build_features(close: pd.DataFrame, bench: pd.Series) -> dict[str, pd.DataFrame]:
    ret = close.pct_change()
    vol20 = ret.rolling(20, min_periods=15).std()
    vol100 = ret.rolling(100, min_periods=70).std()
    f: dict[str, pd.DataFrame] = {}
    for n in (5, 20, 60, 120):
        f[f"r{n}"] = (close / close.shift(n) - 1) / (vol20 * np.sqrt(n))
    f["dist50"] = (close / close.rolling(50, min_periods=40).mean() - 1) / vol20
    f["dist200"] = (close / close.rolling(200, min_periods=150).mean() - 1) / vol20
    f["hi252"] = close / close.rolling(252, min_periods=200).max() - 1
    f["dd60"] = close / close.rolling(60, min_periods=50).max() - 1
    f["volratio"] = np.log(vol20 / vol100)
    b = bench.reindex(close.index).ffill()
    f["rs60"] = (close / close.shift(60) - 1).sub(b / b.shift(60) - 1, axis=0)
    mt = (b / b.rolling(200, min_periods=150).mean() - 1)
    m20 = b / b.shift(20) - 1
    f["mkt_trend"] = pd.DataFrame(np.repeat(mt.values[:, None], close.shape[1], 1), close.index, close.columns)
    f["mkt_r20"] = pd.DataFrame(np.repeat(m20.values[:, None], close.shape[1], 1), close.index, close.columns)
    return f


def build_outcomes(close: pd.DataFrame, h: int = H, cost: float = COST) -> dict[str, pd.DataFrame]:
    entry = close.shift(-1)
    fwd = [close.shift(-(1 + k)) / entry - 1 for k in range(1, h + 1)]   # path k=1..h after entry
    arr = np.stack([x.values for x in fwd])                              # h x T x N
    with np.errstate(invalid="ignore"):
        mae = np.nanmin(arr, axis=0)
        mfe = np.nanmax(arr, axis=0)
    full = np.isfinite(arr).all(axis=0)
    ret = np.where(full, arr[-1] - cost, np.nan)
    idx, cols = close.index, close.columns
    return {"ret": pd.DataFrame(ret, idx, cols), "mae": pd.DataFrame(np.where(full, mae, np.nan), idx, cols),
            "mfe": pd.DataFrame(np.where(full, mfe, np.nan), idx, cols),
            "path": arr, "full": pd.DataFrame(full, idx, cols)}


class AnalogEngine:
    """Fit on a table of (features, outcomes); predict outcome distributions for new situations."""

    def __init__(self, k: int = 300, clip: float = 4.0):
        self.k, self.clip = k, clip

    def fit(self, X: np.ndarray, ret: np.ndarray, mae: np.ndarray, mfe: np.ndarray) -> "AnalogEngine":
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.X = np.clip((X - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)
        self.ret, self.mae, self.mfe = ret, mae, mfe
        return self

    def predict(self, Xq: np.ndarray, chunk: int = 256) -> pd.DataFrame:
        Q = np.clip((Xq - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)
        xx = (self.X ** 2).sum(1)
        rows = []
        for s in range(0, len(Q), chunk):
            q = Q[s:s + chunk]
            d2 = (q ** 2).sum(1)[:, None] + xx[None, :] - 2 * q @ self.X.T
            idx = np.argpartition(d2, self.k, axis=1)[:, :self.k]
            for j in range(len(q)):
                ii = idx[j]
                r, a, m = self.ret[ii], self.mae[ii], self.mfe[ii]
                rows.append((r.mean(), np.median(r), (r > 0).mean(), np.quantile(r, 0.2), np.quantile(a, 0.2),
                             np.quantile(a, 0.1), np.quantile(m, 0.5), np.quantile(m, 0.75),
                             float(np.sqrt(np.maximum(d2[j, ii], 0)).mean())))
        return pd.DataFrame(rows, columns=["mean", "median", "pwin", "q20", "mae_q20", "mae_q10", "mfe_q50", "mfe_q75", "dist"])
