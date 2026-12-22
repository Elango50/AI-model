"""Swing/research universe = NIFTY 100 minus the exclusion list in config/trading_config.yaml (universe.exclude)."""
from __future__ import annotations

from pathlib import Path

import yaml

from core.config import UniverseItem, load_universe

CFG = Path(__file__).resolve().parents[1] / "config" / "trading_config.yaml"


def excluded() -> set[str]:
    try:
        cfg = yaml.safe_load(CFG.read_text(encoding="utf-8")) or {}
        return {str(s).strip().upper() for s in (cfg.get("universe", {}) or {}).get("exclude", []) or []}
    except Exception:
        return set()


def swing_universe() -> list[UniverseItem]:
    ex = excluded()
    return [u for u in load_universe() if u.symbol.upper() not in ex]


def swing_symbols() -> list[str]:
    return [u.symbol for u in swing_universe()]
