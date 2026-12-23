"""Project-wide trial ledger: every strategy/config ever evaluated counts toward multiple-testing (deflated Sharpe).

Counts for older studies are conservative estimates (the exact grids were not logged at the time)."""
from __future__ import annotations

import json
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "models" / "trial_ledger.json"
SEED = {  # study -> approximate number of configurations/variants evaluated
    "false_breakout": 40, "portfolio_v2": 12, "xsec_rank_and_feature_lab": 20, "gap_model": 8,
    "ma_stack_retest": 12, "dual_momentum": 4, "pit_momentum": 3, "intraday_stop_target_grid": 12,
    "intraday_tb_ml": 6, "analog_engine": 6, "basket_filter": 4,
}


def _load() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    return dict(SEED)


def register(study: str, n: int) -> None:
    d = _load()
    d[study] = int(n)
    LEDGER.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")


def others(exclude: str = "swing_tournament") -> int:
    """Trials from every study except `exclude` (the caller adds its own count)."""
    return sum(v for k, v in _load().items() if k != exclude)
