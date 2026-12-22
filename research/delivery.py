"""NSE delivery-% history (sec_bhavdata_full): the share of traded quantity that was actually taken into delivery.
High delivery on a breakout = real accumulation; low = intraday churn. Free daily files, available from ~Dec 2019.
Stored in its own DuckDB file (data/delivery.duckdb) so ingestion never contends with the research store."""
from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import requests

from core.config import DATA_DIR
from .data import BENCH_NAME, RESEARCH_DB
from .universe import swing_symbols

DB = DATA_DIR / "delivery.duckdb"
URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"
START = date(2019, 12, 2)
_lock = threading.Lock()


def _con(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(path or DB))
    con.execute("CREATE TABLE IF NOT EXISTS delivery (d DATE, symbol VARCHAR, deliv_per DOUBLE, deliv_qty DOUBLE, ttl_qty DOUBLE, PRIMARY KEY (d, symbol))")
    con.execute("CREATE TABLE IF NOT EXISTS done (d DATE PRIMARY KEY, status VARCHAR)")
    return con


def parse(csv_bytes: bytes, symbols: set[str], d: date) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(csv_bytes), skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df[(df["SERIES"].astype(str).str.strip() == "EQ") & df["SYMBOL"].isin(symbols)]
    out = pd.DataFrame({"d": d, "symbol": df["SYMBOL"].str.strip(),
                        "deliv_per": pd.to_numeric(df["DELIV_PER"], errors="coerce"),
                        "deliv_qty": pd.to_numeric(df["DELIV_QTY"], errors="coerce"),
                        "ttl_qty": pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce")})
    return out.dropna(subset=["deliv_per"])


def _fetch(d: date, symbols: set[str]) -> tuple[date, str, pd.DataFrame | None]:
    url = URL.format(dmy=d.strftime("%d%m%Y"))
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
            if r.status_code == 404:
                return d, "none", None                       # holiday / not published
            r.raise_for_status()
            return d, "ok", parse(r.content, symbols, d)
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return d, "error", None


def ingest(workers: int = 4, progress=print) -> dict:
    """Resumable: dates already attempted (ok/none) are skipped; errors are retried next run."""
    syms = set(swing_symbols())
    ro = duckdb.connect(str(RESEARCH_DB), read_only=True)
    days = [r[0] for r in ro.execute("SELECT d FROM daily_bars WHERE symbol=? AND d>=? ORDER BY d", [BENCH_NAME, START]).fetchall()]
    ro.close()
    con = _con()
    done = {r[0] for r in con.execute("SELECT d FROM done WHERE status IN ('ok','none')").fetchall()}
    todo = [d for d in days if d not in done]
    stats = {"todo": len(todo), "ok": 0, "none": 0, "error": 0, "rows": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (d, status, df) in enumerate(ex.map(lambda x: _fetch(x, syms), todo), 1):
            with _lock:
                if status == "ok" and df is not None and len(df):
                    con.register("tmp_df", df)
                    con.execute("INSERT OR REPLACE INTO delivery SELECT d, symbol, deliv_per, deliv_qty, ttl_qty FROM tmp_df")
                    con.unregister("tmp_df")
                    stats["rows"] += len(df)
                con.execute("INSERT OR REPLACE INTO done VALUES (?, ?)", [d, status])
            stats[status] += 1
            if i % 100 == 0:
                progress(f"delivery ingest {i}/{len(todo)} {stats}")
    con.close()
    return stats


def load(symbols: list[str] | None = None) -> pd.DataFrame:
    """Long frame (d, symbol, deliv_per, deliv_qty, ttl_qty)."""
    if not DB.exists():
        return pd.DataFrame(columns=["d", "symbol", "deliv_per", "deliv_qty", "ttl_qty"])
    con = duckdb.connect(str(DB), read_only=True)
    df = con.execute("SELECT * FROM delivery").df()
    con.close()
    df["d"] = pd.to_datetime(df["d"])
    return df if symbols is None else df[df["symbol"].isin(symbols)]


if __name__ == "__main__":
    print(ingest())
