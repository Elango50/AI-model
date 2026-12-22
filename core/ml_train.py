"""Shared pure-NumPy model helpers (logistic regression, gradient-boosted stumps, AUC/Brier) and the
MetaFilter feature row. The old cockpit.duckdb meta-filter trainer was retired: the maintained intraday model
is the triple-barrier engine (`engines/triple_barrier_ml.py`)."""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import clock
from .indicators import enrich_bars, round_tick
from .risk import estimate_charges

FEATURE_COLS = [
    "side_buy",
    "setup_orb",
    "setup_vwap",
    "setup_mom",
    "score",
    "rvol",
    "rsi",
    "vwap_dist_pct",
    "ema_spread_atr",
    "atr_pct",
    "orb_width_pct",
    "minutes_from_open",
    "gap_pct",
    "breadth_ratio",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via rank statistic (Mann-Whitney U), pure NumPy."""
    y = y_true.astype(int)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    # Handle ties with average rank
    s = y_score[order]
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(ranks[pos].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


# ------------------------------------------------------------------ Pure NumPy Models
def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 2.5, max_iter: int = 30) -> dict[str, Any]:
    """Standardized L2-regularized Logistic Regression solved via Newton-Raphson (IRLS)."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (X - mean) / std
    n, d = Xs.shape
    Xb = np.hstack([np.ones((n, 1)), Xs])
    w = np.zeros(d + 1, dtype=float)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 0.0  # Do not penalize intercept

    for _ in range(max_iter):
        p = _sigmoid(Xb @ w)
        g = Xb.T @ (p - y) + reg @ w
        W = np.clip(p * (1.0 - p), 1e-6, 0.25)
        H = (Xb.T * W) @ Xb + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= step
        if float(np.max(np.abs(step))) < 1e-5:
            break

    return {
        "type": "logreg",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w.tolist(),
    }


def predict_logreg(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.array(params["mean"], dtype=float)
    std = np.array(params["std"], dtype=float)
    w = np.array(params["weights"], dtype=float)
    Xs = (X - mean) / std
    Xb = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    return _sigmoid(Xb @ w)


def fit_gbstump(
    X: np.ndarray,
    y: np.ndarray,
    n_rounds: int = 45,
    lr: float = 0.12,
    l2: float = 5.0,
    min_leaf: int = 20,
) -> dict[str, Any]:
    """Shallow additive Gradient-Boosted Decision Stumps (log-loss) in pure NumPy."""
    p0 = float(np.clip(y.mean(), 0.05, 0.95))
    init_logit = math.log(p0 / (1.0 - p0))
    F = np.full(len(y), init_logit, dtype=float)
    n, d = X.shape
    stumps: list[dict[str, Any]] = []

    # Precompute candidate split thresholds per feature (quantiles for speed & regularization)
    q_grid = np.linspace(0.15, 0.85, 8)
    thresholds = [np.unique(np.quantile(X[:, j], q_grid)) for j in range(d)]

    for _ in range(n_rounds):
        p = _sigmoid(F)
        g = p - y
        h = np.clip(p * (1.0 - p), 1e-4, 0.25)
        G_tot = float(g.sum())
        H_tot = float(h.sum())
        base_gain = (G_tot ** 2) / (H_tot + l2)

        best_gain = 0.0
        best_stump = None
        for j in range(d):
            col = X[:, j]
            for thr in thresholds[j]:
                left = col <= thr
                n_l = int(left.sum())
                n_r = n - n_l
                if n_l < min_leaf or n_r < min_leaf:
                    continue
                G_l = float(g[left].sum())
                H_l = float(h[left].sum())
                G_r = G_tot - G_l
                H_r = H_tot - H_l
                gain = (G_l ** 2) / (H_l + l2) + (G_r ** 2) / (H_r + l2) - base_gain
                if gain > best_gain:
                    best_gain = gain
                    v_l = -G_l / (H_l + l2)
                    v_r = -G_r / (H_r + l2)
                    best_stump = {"f": int(j), "thr": float(thr), "vl": float(v_l), "vr": float(v_r)}

        if best_stump is None:
            break
        col = X[:, best_stump["f"]]
        step = np.where(col <= best_stump["thr"], best_stump["vl"], best_stump["vr"])
        F += lr * step
        stumps.append(best_stump)

    return {"type": "gbstump", "init_logit": init_logit, "lr": lr, "stumps": stumps}


def predict_gbstump(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    F = np.full(X.shape[0], float(params["init_logit"]), dtype=float)
    lr = float(params["lr"])
    for s in params["stumps"]:
        col = X[:, s["f"]]
        F += lr * np.where(col <= s["thr"], s["vl"], s["vr"])
    return _sigmoid(F)


def predict_model(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    if params["type"] == "gbstump":
        return predict_gbstump(params, X)
    return predict_logreg(params, X)


# ------------------------------------------------------------------ Feature Builder
def build_feature_row(
    *,
    side: str,
    setup: str,
    score: float,
    rvol: float,
    rsi: float,
    close: float,
    vwap: float,
    ema9: float,
    ema21: float,
    atr: float,
    orb_high: float,
    orb_low: float,
    open_day: float,
    prev_close: float,
    minutes_from_open: float,
    breadth_ratio: float,
) -> dict[str, float]:
    vwap_dist_pct = ((close - vwap) / vwap) * 100.0 if vwap > 0 else 0.0
    ema_spread_atr = (ema9 - ema21) / max(atr, 0.01)
    atr_pct = (atr / close) * 100.0 if close > 0 else 0.0
    orb_width_pct = ((orb_high - orb_low) / open_day) * 100.0 if open_day > 0 else 0.0
    gap_pct = ((open_day - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    return {
        "side_buy": 1.0 if side == "BUY" else 0.0,
        "setup_orb": 1.0 if setup == "ORB_BRK" else 0.0,
        "setup_vwap": 1.0 if setup == "VWAP_PULLBACK" else 0.0,
        "setup_mom": 1.0 if setup == "MOMENTUM" else 0.0,
        "score": float(score),
        "rvol": float(rvol),
        "rsi": float(rsi),
        "vwap_dist_pct": float(vwap_dist_pct),
        "ema_spread_atr": float(ema_spread_atr),
        "atr_pct": float(atr_pct),
        "orb_width_pct": float(orb_width_pct),
        "minutes_from_open": float(minutes_from_open),
        "gap_pct": float(gap_pct),
        "breadth_ratio": float(breadth_ratio),
    }
