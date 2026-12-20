"""Daily Kotak Neo Scrip Master CSV loader -> DuckDB `symbol_master` (`data/market_data.duckdb`)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Iterator

import duckdb
import pandas as pd

from core import clock
from core.config import DATA_DIR, kotak_symbol

MARKET_DB_PATH = DATA_DIR / "market_data.duckdb"
MARKET_DB_LOCK = threading.RLock()
_MARKET_DB_VERSION = 0


def market_db_version() -> int:
    with MARKET_DB_LOCK:
        return _MARKET_DB_VERSION


def bump_market_db_version() -> None:
    global _MARKET_DB_VERSION
    with MARKET_DB_LOCK:
        _MARKET_DB_VERSION += 1


@contextmanager
def market_db_conn(
    db_path: Path | None = None,
    *,
    read_only: bool = False,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Serialize all in-process opens of market_data.duckdb to prevent RO/RW config conflicts."""
    db = Path(db_path) if db_path else MARKET_DB_PATH
    if not read_only:
        db.parent.mkdir(parents=True, exist_ok=True)
    with MARKET_DB_LOCK:
        con = duckdb.connect(str(db), read_only=read_only)
        try:
            yield con
        finally:
            con.close()
            if not read_only:
                bump_market_db_version()


def _norm_token(x: Any) -> str:
    s = str(x).strip()
    return s[:-2] if s.endswith(".0") else s


def init_symbol_master_schema(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS symbol_master (
            symbol VARCHAR PRIMARY KEY,
            trading_symbol VARCHAR,
            exchange_segment VARCHAR,
            token VARCHAR,
            lot_size INTEGER,
            tick_size DOUBLE,
            updated_date VARCHAR
        );
        """
    )


def sync_scrip_master_to_duckdb(
    client: Any,
    symbols: list[str],
    *,
    segment: str = "nse_cm",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Download Kotak Scrip Master CSV and persist tokens for the requested universe."""
    src = client.scrip_master(exchange_segment=segment)
    if isinstance(src, dict):
        return {"ok": False, "error": f"scrip_master unavailable: {src}", "mapped": 0, "missing": list(symbols)}

    sm = pd.read_csv(src, dtype=str) if isinstance(src, str) else pd.DataFrame(src).astype(str)
    sm.columns = [str(c).strip() for c in sm.columns]
    tok_col = next(c for c in sm.columns if c.lower() == "psymbol")
    trd_col = next(c for c in sm.columns if c.lower() == "ptrdsymbol")
    lot_col = next((c for c in sm.columns if "lot" in c.lower()), None)
    tick_col = next((c for c in sm.columns if "tick" in c.lower()), None)

    lookup: dict[str, dict[str, Any]] = {}
    for _, row in sm.iterrows():
        trd = str(row[trd_col]).strip().upper()
        if trd in lookup:
            continue
        lot = 1
        tick = 0.05
        if lot_col:
            try:
                lot = max(1, int(float(row[lot_col] or 1)))
            except Exception:
                lot = 1
        if tick_col:
            try:
                tick = float(row[tick_col] or 0.05)
                if tick > 1.0:
                    tick = tick / 100.0
            except Exception:
                tick = 0.05
        lookup[trd] = {
            "trading_symbol": trd,
            "token": _norm_token(row[tok_col]),
            "lot_size": lot,
            "tick_size": tick,
        }

    now_ist = clock.now_ist_or_none()
    upd_date = now_ist.strftime("%Y-%m-%d") if now_ist is not None else datetime.utcnow().strftime("%Y-%m-%d")

    records = []
    sym2tok: dict[str, str] = {}
    missing: list[str] = []

    for s in symbols:
        key = kotak_symbol(s)
        hit = lookup.get(key)
        if hit:
            sym2tok[s] = hit["token"]
            records.append(
                {
                    "symbol": s,
                    "trading_symbol": hit["trading_symbol"],
                    "exchange_segment": segment,
                    "token": hit["token"],
                    "lot_size": hit["lot_size"],
                    "tick_size": hit["tick_size"],
                    "updated_date": upd_date,
                }
            )
        else:
            missing.append(s)

    # Also attempt to map NIFTY 50 index token when present
    for idx_key in ("NIFTY 50", "NIFTY", "NIFTY50"):
        if idx_key in lookup:
            hit = lookup[idx_key]
            records.append(
                {
                    "symbol": "NIFTY 50",
                    "trading_symbol": hit["trading_symbol"],
                    "exchange_segment": segment,
                    "token": hit["token"],
                    "lot_size": 1,
                    "tick_size": 0.05,
                    "updated_date": upd_date,
                }
            )
            break

    db = Path(db_path) if db_path else MARKET_DB_PATH
    with market_db_conn(db, read_only=False) as con:
        init_symbol_master_schema(con)
        if records:
            df = pd.DataFrame(records)
            con.register("_sm_in", df)
            con.execute("INSERT OR REPLACE INTO symbol_master SELECT * FROM _sm_in")
            con.unregister("_sm_in")

    return {"ok": True, "mapped": len(sym2tok), "missing": missing, "sym2tok": sym2tok, "updated_date": upd_date}


def load_cached_symbol_master(db_path: Path | None = None) -> dict[str, str]:
    db = Path(db_path) if db_path else MARKET_DB_PATH
    if not db.exists():
        return {}
    with market_db_conn(db, read_only=True) as con:
        try:
            rows = con.execute("SELECT symbol, token FROM symbol_master").fetchall()
            return {str(r[0]): str(r[1]) for r in rows}
        except Exception:
            return {}
