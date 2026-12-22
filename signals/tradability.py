"""Pre-trade market-structure checks: series (T2T), restricted list, circuit proxy, ex-dividend in the hold window."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "nse_equity_l.csv"
URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
CFG = ROOT / "config" / "trading_config.yaml"


def series_map(max_age_days: float = 7.0) -> dict[str, str]:
    """NSE EQUITY_L.csv: symbol -> series (EQ = normal rolling settlement; BE/BZ/SM = trade-for-trade / restricted). {} on failure."""
    try:
        if not CACHE.exists() or (time.time() - CACHE.stat().st_mtime) > max_age_days * 86400:
            r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            r.raise_for_status()
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_bytes(r.content)
        df = pd.read_csv(CACHE)
        df.columns = [c.strip() for c in df.columns]
        return dict(zip(df["SYMBOL"].astype(str).str.strip(), df["SERIES"].astype(str).str.strip()))
    except Exception:
        return {}


def restricted() -> set[str]:
    try:
        raw = (yaml.safe_load(CFG.read_text(encoding="utf-8")) or {}).get("restricted") or {}
        return {str(s).upper() for s in (raw.get("symbols") or [])}
    except Exception:
        return set()


def check(symbol: str, f: pd.DataFrame, series: dict[str, str], deny: set[str], ex_div_days: int | None, hold_days: int) -> tuple[list[str], list[str]]:
    """(vetoes, notes). `f` is the prepared daily frame ending on the signal day."""
    veto, notes = [], []
    if symbol.upper() in deny:
        veto.append("on your restricted list (config: restricted.symbols)")
    s = series.get(symbol)
    if s and s != "EQ":
        veto.append(f"series {s}: trade-for-trade/restricted segment (no normal delivery swing)")
    last, prev = f.iloc[-1], f.iloc[-2]
    ret = float(last["close"] / prev["close"] - 1)
    if abs(ret) >= 0.095 or (last["high"] == last["low"] and last["volume"] > 0):
        veto.append(f"at/near circuit limit ({ret*100:+.1f}% on the day): fills and exits unreliable")
    if ex_div_days is not None and 0 <= ex_div_days <= hold_days:
        notes.append(f"ex-dividend in {ex_div_days}d: price drops by the dividend on the ex-date; the fixed stop/target are not adjusted")
    return veto, notes
