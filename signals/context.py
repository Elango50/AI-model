"""Live company context (yfinance): earnings proximity, headline risk/sentiment, fundamentals snapshot.

IMPORTANT: none of this has point-in-time history, so it cannot be backtested.
  - earnings within `EARN_VETO_DAYS`  -> VETO (conventional gap-risk avoidance, not a fitted rule)
  - severe adverse headline keywords  -> VETO (conservative)
  - general sentiment score, revenue/profit growth -> SHADOW ONLY: shown and logged, never used for the decision.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from typing import Any

import yfinance as yf

EARN_VETO_DAYS = 3
SEVERE = ("fraud", "probe", "raid", "default", "sebi order", "sebi bars", "resign", "penalty", "arrest", "insolvency",
          "downgrade", "profit warning", "plunge", "ban ", "scam", "investigation", "recall", "short seller")
POS = ("contract", "order win", "wins", "bags", "upgrade", "record", "beats", "surge", "profit rises", "approval",
       "expands", "buyback", "dividend", "raises guidance", "strong")
NEG = ("falls", "slump", "misses", "cut", "weak", "loss", "decline", "concern", "delay", "lawsuit", "fine", "drop")


def _score_text(txt: str) -> tuple[int, bool]:
    t = f" {txt.lower()} "
    s = sum(w in t for w in POS) - sum(w in t for w in NEG)
    return s, any(w in t for w in SEVERE)


def _one(sym: str) -> dict[str, Any]:
    out: dict[str, Any] = {"symbol": sym, "earnings_in_days": None, "next_earnings": None, "ex_div_in_days": None, "headlines": [],
                           "sentiment_shadow": None, "severe_news": False, "rev_growth_yoy_pct": None,
                           "profit_growth_yoy_pct": None, "errors": []}
    t = yf.Ticker(f"{sym}.NS")
    try:
        cal = t.calendar or {}
        ed = [d for d in (cal.get("Earnings Date") or []) if isinstance(d, date)]
        fut = [d for d in ed if d >= date.today()]
        if fut:
            out["next_earnings"] = str(min(fut))
            out["earnings_in_days"] = (min(fut) - date.today()).days
        xd = cal.get("Ex-Dividend Date")
        if isinstance(xd, date) and xd >= date.today():
            out["ex_div_in_days"] = (xd - date.today()).days
    except Exception as e:
        out["errors"].append(f"calendar:{type(e).__name__}")
    try:
        items = t.news or []
        scores, sev = [], False
        for it in items[:8]:
            c = it.get("content", it)
            title = str(c.get("title") or "")
            if not title:
                continue
            pub = str(c.get("pubDate") or "")
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(pub.replace("Z", "+00:00"))).days
            except Exception:
                age = 99
            if age > 7:
                continue
            sc, sv = _score_text(title + " " + str(c.get("summary") or ""))
            scores.append(sc)
            sev = sev or sv
            out["headlines"].append({"title": title[:140], "age_days": age, "score": sc})
        out["sentiment_shadow"] = round(sum(scores) / len(scores), 2) if scores else None
        out["severe_news"] = sev
    except Exception as e:
        out["errors"].append(f"news:{type(e).__name__}")
    try:
        q = t.quarterly_income_stmt
        if q is not None and not q.empty and q.shape[1] >= 5:
            rev = q.loc["Total Revenue"] if "Total Revenue" in q.index else None
            ni = q.loc["Net Income"] if "Net Income" in q.index else None
            if rev is not None and rev.iloc[4] and rev.iloc[4] > 0:
                out["rev_growth_yoy_pct"] = round(float(rev.iloc[0] / rev.iloc[4] - 1) * 100, 1)
            if ni is not None and ni.iloc[4] and ni.iloc[4] > 0:
                out["profit_growth_yoy_pct"] = round(float(ni.iloc[0] / ni.iloc[4] - 1) * 100, 1)
    except Exception as e:
        out["errors"].append(f"fundamentals:{type(e).__name__}")
    return out


def fetch_context(symbols: list[str], workers: int = 6) -> dict[str, dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return {r["symbol"]: r for r in ex.map(_one, symbols)}


def veto_reasons(ctx: dict[str, Any]) -> list[str]:
    r = []
    d = ctx.get("earnings_in_days")
    if d is not None and 0 <= d <= EARN_VETO_DAYS:
        r.append(f"results in {d}d ({ctx.get('next_earnings')})")
    if ctx.get("severe_news"):
        r.append("severe adverse headline in last 7d")
    return r
