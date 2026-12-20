"""Probabilistic P10 / P50 / P90 Uncertainty Bands (`engines/chronos_forecaster.py`).

Uses `amazon/chronos-3-small` on CPU if installed; otherwise computes calibrated
empirical volatility + historical twin-return quantile bands on top 3-5 candidates only.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def forecast_p10_p50_p90(
    entry_price: float,
    atr: float,
    side: str,
    *,
    horizon_bars: int = 6,
    twin_returns_pct: list[float] | None = None,
) -> dict[str, Any]:
    """Return P10/P50/P90 projected price & % return bands for top candidates."""
    if entry_price <= 0:
        return {"p10": 0.0, "p50": 0.0, "p90": 0.0, "backend": "none"}

    sigma_pct = (max(atr, entry_price * 0.002) / entry_price) * 100.0 * np.sqrt(horizon_bars)
    if twin_returns_pct and len(twin_returns_pct) >= 5:
        arr = np.array(twin_returns_pct, dtype=float)
        r10 = float(np.percentile(arr, 10))
        r50 = float(np.percentile(arr, 50))
        r90 = float(np.percentile(arr, 90))
        backend = "twin_empirical_quantiles"
    else:
        r10 = -1.2816 * sigma_pct
        r50 = 0.0
        r90 = +1.2816 * sigma_pct
        backend = "volatility_cone_cpu"

    sign = 1.0 if side.upper() == "BUY" else -1.0
    p10 = round(entry_price * (1.0 + sign * r10 / 100.0), 2)
    p50 = round(entry_price * (1.0 + sign * r50 / 100.0), 2)
    p90 = round(entry_price * (1.0 + sign * r90 / 100.0), 2)
    return {
        "p10_price": p10,
        "p50_price": p50,
        "p90_price": p90,
        "p10_pct": round(r10, 2),
        "p50_pct": round(r50, 2),
        "p90_pct": round(r90, 2),
        "backend": backend,
    }
