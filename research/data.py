"""Daily OHLCV store (yfinance, split/dividend adjusted) cached in DuckDB for research."""
from __future__ import annotations

import time
from pathlib import Path

import duckdb
import pandas as pd
import yfinance as yf

from core.config import DATA_DIR

RESEARCH_DB = DATA_DIR / "research.duckdb"
BENCH = "^NSEI"
BENCH_NAME = "NIFTY50"


def _con(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    p = Path(path) if path else RESEARCH_DB
    p.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(p))
    con.execute(
        """CREATE TABLE IF NOT EXISTS daily_bars (
            symbol VARCHAR, d DATE, open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
            PRIMARY KEY (symbol, d))"""
    )
    return con


def _tk(sym: str) -> str:
    return sym if sym.startswith("^") else f"{sym.strip().upper()}.NS"


def _download_batch(tickers: list[str], years: int, retries: int = 3) -> pd.DataFrame:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            raw = yf.download(
                tickers, period=f"{years}y", interval="1d", group_by="ticker",
                auto_adjust=True, progress=False, threads=True,
            )
            if raw is not None and not raw.empty:
                return raw
        except Exception as exc:  # network / rate limit
            last = exc
        time.sleep(2.0 * (attempt + 1))
    if last:
        raise RuntimeError(f"yfinance download failed: {last}")
    return pd.DataFrame()


def refresh_daily(symbols: list[str], years: int = 10, *, batch: int = 20, db_path: Path | None = None) -> dict:
    """Download adjusted daily bars for symbols + NIFTY benchmark and upsert them. Returns a coverage summary."""
    con = _con(db_path)
    names = [BENCH_NAME] + list(symbols)
    tmap = {BENCH_NAME: BENCH, **{s: _tk(s) for s in symbols}}
    got, missing = 0, []
    for i in range(0, len(names), batch):
        chunk = names[i : i + batch]
        tks = [tmap[n] for n in chunk]
        raw = _download_batch(tks, years)
        for n, tk in zip(chunk, tks):
            try:
                sub = raw[tk] if isinstance(raw.columns, pd.MultiIndex) else raw
                sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
            except Exception:
                sub = pd.DataFrame()
            if sub is None or sub.empty:
                missing.append(n)
                continue
            df = pd.DataFrame(
                {
                    "symbol": n,
                    "d": pd.to_datetime(sub.index).tz_localize(None).normalize(),
                    "open": sub["Open"].to_numpy(float),
                    "high": sub["High"].to_numpy(float),
                    "low": sub["Low"].to_numpy(float),
                    "close": sub["Close"].to_numpy(float),
                    "volume": sub["Volume"].fillna(0).to_numpy(float),
                }
            )
            df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
            con.execute("DELETE FROM daily_bars WHERE symbol = ?", [n])
            con.execute("INSERT INTO daily_bars SELECT symbol, d, open, high, low, close, volume FROM df")
            got += 1
    summary = con.execute(
        "SELECT COUNT(DISTINCT symbol), MIN(d), MAX(d), COUNT(*) FROM daily_bars"
    ).fetchone()
    con.close()
    return {"downloaded": got, "missing": missing, "symbols": summary[0],
            "first": str(summary[1]), "last": str(summary[2]), "rows": summary[3]}


def load_daily(symbols: list[str] | None = None, *, db_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Return {symbol: OHLCV DataFrame indexed by date}; includes BENCH_NAME when stored."""
    con = _con(db_path)
    if symbols is None:
        df = con.execute("SELECT * FROM daily_bars ORDER BY symbol, d").df()
    else:
        keep = sorted({*symbols, BENCH_NAME, *EXTRAS})
        df = con.execute("SELECT * FROM daily_bars WHERE symbol IN (SELECT UNNEST(?)) ORDER BY symbol, d", [keep]).df()
    con.close()
    out: dict[str, pd.DataFrame] = {}
    for sym, g in df.groupby("symbol"):
        if symbols is not None and sym != BENCH_NAME and sym not in symbols and sym not in EXTRAS:
            continue
        g = g.drop(columns="symbol").set_index("d")
        g.index = pd.DatetimeIndex(g.index)
        out[str(sym)] = g
    return out


# Global / macro context series used as market-direction inputs (all known before the next Indian open).
EXTRAS = {"SPX": "^GSPC", "NASDAQ": "^IXIC", "NIKKEI": "^N225", "HSI": "^HSI", "INDIAVIX": "^INDIAVIX",
          "DXY": "DX-Y.NYB", "BRENT": "BZ=F", "US10Y": "^TNX", "USDINR": "INR=X"}


def refresh_extras(years: int = 10, db_path: Path | None = None) -> dict:
    con = _con(db_path)
    raw = _download_batch(list(EXTRAS.values()), years)
    got, missing = 0, []
    for n, tk in EXTRAS.items():
        try:
            sub = raw[tk].dropna(subset=["Close"])
        except Exception:
            sub = pd.DataFrame()
        if sub.empty:
            missing.append(n)
            continue
        close = sub["Close"].to_numpy(float)
        df = pd.DataFrame({"symbol": n, "d": pd.to_datetime(sub.index).tz_localize(None).normalize(),
                           "open": sub["Open"].fillna(sub["Close"]).to_numpy(float),
                           "high": sub["High"].fillna(sub["Close"]).to_numpy(float),
                           "low": sub["Low"].fillna(sub["Close"]).to_numpy(float), "close": close,
                           "volume": sub["Volume"].fillna(0).to_numpy(float)})
        df = df[df["close"] > 0]
        con.execute("DELETE FROM daily_bars WHERE symbol = ?", [n])
        con.execute("INSERT INTO daily_bars SELECT symbol, d, open, high, low, close, volume FROM df")
        got += 1
    con.close()
    return {"downloaded": got, "missing": missing}


def refresh_recent(symbols: list[str], *, period: str = "1mo", db_path: Path | None = None) -> dict:
    """Cheap incremental upsert of the latest bars (daily job). Run a full refresh_daily weekly so that
    dividend/split adjustment of history stays consistent."""
    con = _con(db_path)
    names = [BENCH_NAME] + list(symbols) + list(EXTRAS)
    tmap = {BENCH_NAME: BENCH, **{s: _tk(s) for s in symbols}, **EXTRAS}
    n_rows = 0
    for i in range(0, len(names), 25):
        chunk = names[i : i + 25]
        tks = [tmap[n] for n in chunk]
        try:
            raw = yf.download(tks, period=period, interval="1d", group_by="ticker", auto_adjust=True,
                              progress=False, threads=True)
        except Exception:
            continue
        for n, tk in zip(chunk, tks):
            try:
                sub = raw[tk].dropna(subset=["Close"])
            except Exception:
                continue
            if sub.empty:
                continue
            df = pd.DataFrame({"symbol": n, "d": pd.to_datetime(sub.index).tz_localize(None).normalize(),
                               "open": sub["Open"].fillna(sub["Close"]).to_numpy(float),
                               "high": sub["High"].fillna(sub["Close"]).to_numpy(float),
                               "low": sub["Low"].fillna(sub["Close"]).to_numpy(float),
                               "close": sub["Close"].to_numpy(float), "volume": sub["Volume"].fillna(0).to_numpy(float)})
            df = df[df["close"] > 0]
            con.execute("INSERT OR REPLACE INTO daily_bars SELECT symbol, d, open, high, low, close, volume FROM df")
            n_rows += len(df)
    con.close()
    return {"upserted_rows": n_rows}
