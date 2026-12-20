"""CPU Matrix-Profile Historical Pattern Twin Matcher (`engines/stumpy_matcher.py`).

Uses real `stumpy.mass()` (Numba-accelerated z-normalized Euclidean distance) when
available, with an exact vectorized pure-NumPy fallback.
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    import stumpy as _stumpy  # type: ignore
    _HAS_STUMPY = True
except Exception:
    _stumpy = None
    _HAS_STUMPY = False


def _z_norm(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=float)
    return (arr - float(np.mean(arr))) / std


def find_top_twins(
    query_closes: np.ndarray,
    hist_closes: np.ndarray,
    *,
    horizon: int = 6,
    top_k: int = 10,
    side: str = "BUY",
) -> dict[str, Any]:
    """Find top-K non-overlapping z-normalized historical twins and forward win-rate."""
    q = np.asarray(query_closes, dtype=np.float64)
    h = np.asarray(hist_closes, dtype=np.float64)
    m = len(q)
    if m < 5 or len(h) < m + horizon + 10:
        return {"twins_found": 0, "win_rate_pct": 50.0, "avg_fwd_pct": 0.0, "fwd_returns": [], "backend": "insufficient"}

    # Ensure search window leaves `horizon` bars after every matched subsequence
    search_ts = h[:-horizon]
    backend = "numpy_mp"
    dists: np.ndarray | None = None

    if _HAS_STUMPY and np.std(q) >= 1e-8:
        try:
            dists = np.asarray(_stumpy.mass(q, search_ts), dtype=np.float64)
            backend = "stumpy_mass"
        except Exception:
            dists = None

    if dists is None:
        q_z = _z_norm(q)
        n_win = len(search_ts) - m + 1
        try:
            from numpy.lib.stride_tricks import sliding_window_view
            wins = sliding_window_view(search_ts, m)
            means = wins.mean(axis=1, keepdims=True)
            stds = np.where(wins.std(axis=1, keepdims=True) < 1e-8, 1.0, wins.std(axis=1, keepdims=True))
            dists = np.linalg.norm((wins - means) / stds - q_z, axis=1)
        except Exception:
            dists = np.array([np.linalg.norm(_z_norm(search_ts[i : i + m]) - q_z) for i in range(n_win)], dtype=np.float64)

    dists = np.where(np.isfinite(dists), dists, 1e9)
    excl = max(2, m // 2)
    order = np.argsort(dists)
    chosen: list[int] = []
    for idx in order:
        ii = int(idx)
        if ii + m - 1 + horizon >= len(h):
            continue
        if all(abs(ii - c) >= excl for c in chosen):
            chosen.append(ii)
            if len(chosen) >= top_k:
                break

    fwd_rets = []
    for idx in chosen:
        entry_px = float(h[idx + m - 1])
        exit_px = float(h[idx + m - 1 + horizon])
        if entry_px <= 0:
            continue
        raw_ret = ((exit_px - entry_px) / entry_px) * 100.0
        dir_ret = raw_ret if side.upper() == "BUY" else -raw_ret
        fwd_rets.append(round(dir_ret, 3))

    if not fwd_rets:
        return {"twins_found": 0, "win_rate_pct": 50.0, "avg_fwd_pct": 0.0, "fwd_returns": [], "backend": backend}

    arr_r = np.array(fwd_rets, dtype=float)
    return {
        "twins_found": len(fwd_rets),
        "win_rate_pct": round(float((arr_r > 0).mean()) * 100.0, 1),
        "avg_fwd_pct": round(float(arr_r.mean()), 3),
        "fwd_returns": fwd_rets,
        "min_dist": round(float(dists[chosen[0]]), 3),
        "backend": backend,
    }
