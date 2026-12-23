"""Corporate actions and company news, read from public sources and used as a SAFETY layer.

* Authoritative events: yfinance `splits` (stock splits and bonus issues both appear there as a ratio) with the ex-date.
* News: yfinance headlines plus Google News RSS (public, no key), scanned for corporate-action keywords.
* Use: a stock whose split/bonus/demerger ex-date is close (just happened or about to) is BLOCKED from new ideas:
  price levels, stops and indicator history are not comparable across the re-basing. Announcements found only in the
  news are a CAUTION. The ratio also drives split-adjustment of the 5-minute history in charts.
Cache: data/corp_actions.json, refreshed by Sync (and on demand per symbol).
"""
from __future__ import annotations

import json
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus

import pandas as pd
import requests
import yfinance as yf

from core import clock
from core.config import DATA_DIR

CACHE = DATA_DIR / "corp_actions.json"
BLOCK_BEFORE_DAYS = 5          # ex-date up to 5 calendar days ahead
BLOCK_AFTER_DAYS = 3           # and 3 days after (re-basing, thin history)
NEWS_DAYS = 14
KEYWORDS: dict[str, tuple[str, ...]] = {
    "SPLIT": ("stock split", "share split", "sub-division", "subdivision", "sub division", "face value", "splits "),
    "BONUS": ("bonus issue", "bonus share", "bonus shares", "bonus "),
    "RIGHTS": ("rights issue", "rights entitlement"),
    "BUYBACK": ("buyback", "buy-back", "buy back"),
    "DEMERGER": ("demerger", "de-merger", "spin-off", "spinoff", "hive off", "hive-off"),
    "MERGER": ("merger", "amalgamation", "acquisition"),
    "DELIST": ("delisting", "delist "),
    "RECORD_DATE": ("record date",),
}
HARD = ("SPLIT", "BONUS", "DEMERGER", "DELIST")          # block when an ex-date is near
_lock = threading.Lock()
_mem: dict[str, Any] = {"mtime": 0.0, "data": {}}


def _flags(text: str) -> list[str]:
    t = f" {text.lower()} "
    return [k for k, ws in KEYWORDS.items() if any(w in t for w in ws)]


def _age(ts: pd.Timestamp | None) -> int:
    if ts is None:
        return 99
    try:
        return max(0, (clock.now_ist() - ts.tz_convert("Asia/Kolkata")).days)
    except Exception:
        return 99


def _yf_events(sym: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        sp = yf.Ticker(f"{sym}.NS").splits
        today = clock.today_ist()
        for ts, ratio in sp.items():
            d = pd.Timestamp(ts).date()
            if (today - d).days <= 45 or d >= today:
                out.append({"kind": "SPLIT_OR_BONUS", "ratio": float(ratio), "ex_date": str(d), "source": "yfinance"})
    except Exception:
        pass
    return out


def _yf_news(sym: str) -> list[dict[str, Any]]:
    out = []
    try:
        for it in (yf.Ticker(f"{sym}.NS").news or [])[:10]:
            c = it.get("content", it)
            title = str(c.get("title") or "")
            if not title:
                continue
            ts = pd.Timestamp(str(c.get("pubDate") or "")) if c.get("pubDate") else None
            url = ((c.get("canonicalUrl") or {}).get("url")) or c.get("link") or ""
            out.append({"title": title[:200], "ts": ts.isoformat() if ts is not None else None, "age_days": _age(ts), "src": "Yahoo", "url": url, "flags": _flags(title)})
    except Exception:
        pass
    return out


def _google_news(sym: str) -> list[dict[str, Any]]:
    out = []
    try:
        q = quote_plus(f'"{sym}" NSE share when:{NEWS_DAYS}d')
        r = requests.get(f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en", timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if not r.ok:
            return out
        for it in ET.fromstring(r.content).iter("item"):
            title = (it.findtext("title") or "").strip()
            if not title:
                continue
            ts = None
            try:
                ts = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate") or "")).tz_convert("Asia/Kolkata")
            except Exception:
                pass
            src = (it.findtext("source") or "").strip() or "Google News"
            out.append({"title": title[:200], "ts": ts.isoformat() if ts is not None else None, "age_days": _age(ts), "src": src, "url": it.findtext("link") or "", "flags": _flags(title)})
            if len(out) >= 10:
                break
    except Exception:
        pass
    return out


def fetch_one(sym: str) -> dict[str, Any]:
    news = _yf_news(sym) + _google_news(sym)
    seen, uniq = set(), []
    for n in sorted(news, key=lambda x: x["age_days"]):
        k = n["title"].lower()[:90]
        if k in seen or n["age_days"] > NEWS_DAYS:
            continue
        seen.add(k)
        uniq.append(n)
    return {"events": _yf_events(sym), "news": uniq[:8], "fetched": clock.stamp()}


def refresh(symbols: list[str], progress: Callable[[str], None] | None = None, workers: int = 8) -> dict[str, Any]:
    data: dict[str, Any] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, s): s for s in symbols}
        for f, s in futs.items():
            try:
                data[s] = f.result(timeout=60)
            except Exception as e:
                data[s] = {"events": [], "news": [], "error": f"{type(e).__name__}"}
            done += 1
            if progress and done % 20 == 0:
                progress(f"corporate actions + news: {done}/{len(symbols)}")
    payload = {"asof": clock.stamp(), "data": data}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(CACHE)
    n_ev = sum(1 for v in data.values() if v.get("events"))
    return {"symbols": len(data), "with_events": n_ev, "flagged_news": sum(1 for v in data.values() if any(n["flags"] for n in v.get("news", [])))}


def load() -> dict[str, Any]:
    with _lock:
        try:
            m = CACHE.stat().st_mtime
        except FileNotFoundError:
            return {}
        if m != _mem["mtime"]:
            try:
                _mem["data"] = json.loads(CACHE.read_text(encoding="utf-8")).get("data", {})
                _mem["mtime"] = m
            except Exception:
                return _mem["data"]
        return _mem["data"]


def update_symbol(sym: str) -> dict[str, Any]:
    """Re-fetch one symbol and merge into the cache (used when its chart is opened)."""
    rec = fetch_one(sym)
    with _lock:
        try:
            payload = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {"data": {}}
        except Exception:
            payload = {"data": {}}
        payload.setdefault("data", {})[sym] = rec
        payload["asof"] = clock.stamp()
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(CACHE)
    return rec


def split_map(sym: str) -> dict[str, float]:
    """ex_date -> price ratio for stock splits/bonus issues (authoritative; used to adjust unadjusted intraday history)."""
    return {e["ex_date"]: float(e["ratio"]) for e in load().get(sym, {}).get("events", []) if e.get("kind") == "SPLIT_OR_BONUS" and e.get("ratio", 0) > 1}


def status(sym: str, today: date | None = None, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """{'block': bool, 'caution': bool, 'reasons': [...], 'events': [...], 'flags': [...]}"""
    rec = record if record is not None else load().get(sym, {})
    today = today or clock.today_ist()
    reasons, caution, block = [], [], False
    for e in rec.get("events", []):
        try:
            d = datetime.strptime(e["ex_date"], "%Y-%m-%d").date()
        except Exception:
            continue
        delta = (d - today).days                     # >0 upcoming, <=0 already effective
        if -BLOCK_AFTER_DAYS <= delta <= BLOCK_BEFORE_DAYS:
            block = True
            ratio = e.get("ratio")
            word = "split/bonus" + (f" {ratio:g}:1" if ratio else "")
            reasons.append(f"{word} {'effective ' + str(abs(delta)) + 'd ago' if delta <= 0 else 'ex-date in ' + str(delta) + 'd'} ({e['ex_date']}): price levels re-based, history not comparable")
    flags = sorted({f for n in rec.get("news", []) if n.get("age_days", 99) <= NEWS_DAYS for f in n.get("flags", [])})
    if not block:
        for f in flags:
            if f in HARD:
                caution.append(f"news mentions {f.lower().replace('_', ' ')} in the last {NEWS_DAYS} days: check before trading")
            elif f in ("RIGHTS", "BUYBACK", "MERGER", "RECORD_DATE"):
                caution.append(f"news mentions {f.lower().replace('_', ' ')}")
    return {"block": block, "caution": bool(caution), "reasons": reasons, "notes": caution, "events": rec.get("events", []), "flags": flags}
