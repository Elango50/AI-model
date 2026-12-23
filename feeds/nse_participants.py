"""Crawl NSE's public participant-wise open-interest CSVs (FII / DII / Pro / Client positions in index & stock F&O).

Static files from nsearchives.nseindia.com (no API, no login), published after each close -> point-in-time by construction.
Output: data/pit/participant_oi.csv (one row per date x participant). Resumable; polite pacing.
Run: python -m feeds.nse_participants [start] [end]   (daily job: run for the last few days)"""
from __future__ import annotations

import io
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PIT = ROOT / "data" / "pit"
OUT = PIT / "participant_oi.csv"
DONE = PIT / "participant_done.txt"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
URL = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{dmy}.csv"
COLS = ["participant", "fut_idx_long", "fut_idx_short", "fut_stk_long", "fut_stk_short", "opt_idx_call_long", "opt_idx_put_long",
        "opt_idx_call_short", "opt_idx_put_short", "opt_stk_call_long", "opt_stk_put_long", "opt_stk_call_short",
        "opt_stk_put_short", "total_long", "total_short"]


def parse(text: str, d: date) -> pd.DataFrame | None:
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 5:
        return None
    df = pd.read_csv(io.StringIO("\n".join(lines[2:])), header=None, names=COLS)
    df["participant"] = df["participant"].astype(str).str.strip()
    df = df[df["participant"].isin(["Client", "DII", "FII", "Pro"])]
    for c in COLS[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.insert(0, "d", d.isoformat())
    return df if len(df) == 4 else None


def run(start: date, end: date, pause: float = 0.5) -> None:
    PIT.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    sess, d, n = requests.Session(), start, 0
    while d <= end:
        if d.weekday() < 5 and d.isoformat() not in done:
            txt = None
            for attempt in range(3):
                try:
                    r = sess.get(URL.format(dmy=d.strftime("%d%m%Y")), headers=UA, timeout=30)
                except requests.RequestException:
                    time.sleep(3 * (attempt + 1))
                    continue
                if r.status_code == 200 and b"Participant" in r.content[:200]:
                    txt = r.text
                if r.status_code in (403, 429):
                    time.sleep(20 * (attempt + 1))
                    continue
                break
            if txt:
                part = parse(txt, d)
                if part is not None:
                    part.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            with DONE.open("a") as f:
                f.write(d.isoformat() + "\n")
            n += 1
            if n % 100 == 0:
                print(d, n, flush=True)
            time.sleep(pause)
        d += timedelta(days=1)
    print("finished", start, end)


if __name__ == "__main__":
    s = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2015, 6, 1)
    e = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date(2026, 12, 23)
    run(s, e)
