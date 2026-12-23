"""Crawl NSE's public daily bhavcopy archive (static files, no API/login) for point-in-time prices of ever-Nifty-100 names.

Prices are UNADJUSTED (raw traded prices), which is fine for names that were delisted/merged without splits; for any
name with a split/bonus the series would need adjustment (check with research/dq.py before use).
Resumable: dates already processed are listed in data/pit/bhav_done.txt. Polite: sequential, ~0.6s between requests.
Run: python -m feeds.nse_bhavcopy [start YYYY-MM-DD] [end YYYY-MM-DD]"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PIT = ROOT / "data" / "pit"
OUT = PIT / "bhav_extra.csv"
DONE = PIT / "bhav_done.txt"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
OLD = "https://nsearchives.nseindia.com/content/historical/EQUITIES/{y}/{mon}/cm{dd}{mon}{y}bhav.csv.zip"
NEW = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def wanted_symbols() -> set[str]:
    iv = pd.read_csv(PIT / "NIFTY100_intervals.csv")
    s = set(iv.current_symbol) | set(iv.symbol_at_entry)
    rn = PIT / "symbol_renames.csv"
    if rn.exists():
        r = pd.read_csv(rn)
        s |= set(r.old_symbol) | set(r.new_symbol)
    return {x for x in s if isinstance(x, str)}


def _fetch(d: date, sess: requests.Session) -> bytes | None:
    urls = [NEW, OLD] if d >= date(2024, 7, 8) else [OLD, NEW]
    for u in urls:
        url = u.format(y=d.year, mon=MON[d.month - 1], dd=f"{d.day:02d}", ymd=d.strftime("%Y%m%d"))
        for attempt in range(3):
            try:
                r = sess.get(url, headers=UA, timeout=40)
            except requests.RequestException:
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 200 and r.content[:2] == b"PK":
                return r.content
            if r.status_code in (403, 429):
                time.sleep(20 * (attempt + 1))
                continue
            break  # 404 = no file on this date/format
    return None


def parse(raw: bytes, keep: set[str]) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]))
    if "TckrSymb" in df.columns:
        df = df.rename(columns={"TckrSymb": "symbol", "SctySrs": "series", "TradDt": "d", "OpnPric": "open", "HghPric": "high",
                                "LwPric": "low", "ClsPric": "close", "TtlTradgVol": "volume"})
    else:
        df = df.rename(columns={"SYMBOL": "symbol", "SERIES": "series", "TIMESTAMP": "d", "OPEN": "open", "HIGH": "high",
                                "LOW": "low", "CLOSE": "close", "TOTTRDQTY": "volume"})
    df = df[df["series"].isin(["EQ", "BE", "BZ"]) & df["symbol"].isin(keep)].copy()
    df["d"] = pd.to_datetime(df["d"], format="mixed")
    return df[["symbol", "d", "open", "high", "low", "close", "volume"]]


def run(start: date, end: date, pause: float = 0.6) -> None:
    PIT.mkdir(parents=True, exist_ok=True)
    keep = wanted_symbols()
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    sess = requests.Session()
    d, n = start, 0
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            raw = _fetch(d, sess)
            if raw is not None:
                part = parse(raw, keep)
                part.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            with DONE.open("a") as f:
                f.write(d.isoformat() + "\n")
            n += 1
            if n % 50 == 0:
                print(d, "processed", n, flush=True)
            time.sleep(pause)
        d += timedelta(days=1)
    print("finished", start, end)


if __name__ == "__main__":
    s = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2015, 6, 1)
    e = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date(2026, 12, 23)
    run(s, e)
