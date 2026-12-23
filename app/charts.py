"""Read-only market-data endpoints for the Terminal page: watchlist, quote and OHLCV candles.

Sources: `data/market_data.duckdb` (5-minute bars, ~60 sessions), `data/research.duckdb` (10y daily), and, when the
Kotak feed is live, today's in-memory bars from the screener. Prices are never fabricated: on the MOCK feed the
simulator's bars are NOT merged into charts.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from core import clock
from feeds.scrip_master import MARKET_DB_PATH, market_db_conn
from research.data import BENCH_NAME, load_daily
from signals import corp_actions, swing_suggest

router = APIRouter()
_engine: Any = None

TF_MIN = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}
DEFAULT_DAYS = {"5m": 10, "15m": 30, "30m": 45, "1h": 62}
SESSION_OPEN_MIN = 9 * 60 + 15


def bind(engine: Any) -> None:
    global _engine
    _engine = engine


def _live() -> bool:
    return bool(_engine is not None and getattr(_engine, "feed_mode", "") == "KOTAK")


def _valid(sym: str) -> str:
    s = sym.upper()
    if s != BENCH_NAME and (_engine is None or s not in set(_engine.symbols)):
        raise HTTPException(status_code=404, detail=f"unknown symbol {sym}")
    return s


def _epoch(ts: pd.Series) -> pd.Series:
    """Naive IST wall time -> epoch seconds as if UTC, so the chart axis shows IST."""
    return (pd.to_datetime(ts).astype("datetime64[s]").astype("int64")).astype("int64")


def _db_5m(sym: str, days: int) -> pd.DataFrame:
    if not MARKET_DB_PATH.exists():
        return pd.DataFrame()
    with market_db_conn(read_only=True) as con:
        df = con.execute(
            """
            SELECT candle_close_ist - INTERVAL 5 MINUTE AS ts, trade_date, open, high, low, close, volume
            FROM bars_5m WHERE symbol = ?
              AND trade_date IN (SELECT DISTINCT trade_date FROM bars_5m ORDER BY trade_date DESC LIMIT ?)
            ORDER BY ts
            """,
            [sym, days],
        ).df()
    return df


def _live_5m(sym: str) -> pd.DataFrame:
    if not _live():
        return pd.DataFrame()
    c = _engine.candles
    with c._lock:
        bars = list(c._bars.get(sym, []))
    if not bars:
        return pd.DataFrame()
    df = pd.DataFrame(bars)[["ts", "trade_date", "open", "high", "low", "close", "volume"]]
    df["ts"] = pd.to_datetime(df["ts"]).dt.floor("s")
    return df


SPLIT_RATIOS = (2.0, 3.0, 4.0, 5.0, 10.0, 20.0)


def split_factor(prev_close: float | None, next_open: float | None) -> float:
    """Forward split/bonus detector between two sessions. The 5-minute store is not split-adjusted, so a 4:1 split
    makes the old session look 4x pricier. Only clean, common ratios are treated as splits (never a plain gap)."""
    if not prev_close or not next_open or next_open <= 0:
        return 1.0
    r = prev_close / next_open
    for k in SPLIT_RATIOS:
        if abs(r / k - 1) < 0.12:
            return k
    return 1.0


def adjust_splits(df: pd.DataFrame, known: dict[str, float] | None = None) -> pd.DataFrame:
    """Back-adjust earlier sessions for any detected split so the series is continuous."""
    if df.empty or df["trade_date"].nunique() < 2:
        return df
    d = df.copy()
    days = list(d["trade_date"].drop_duplicates())
    factor, adj = 1.0, {}
    for i in range(len(days) - 1, 0, -1):
        prev, cur = d[d["trade_date"] == days[i - 1]], d[d["trade_date"] == days[i]]
        day_key = str(pd.Timestamp(days[i]).date())
        if known and day_key in known:               # authoritative ratio (corporate-action feed) beats price detection
            f = float(known[day_key])
        else:
            f = split_factor(float(prev["close"].iloc[-1]), float(cur["open"].iloc[0]))
        factor *= f
        if factor != 1.0:
            adj[days[i - 1]] = factor
    for day, f in adj.items():
        m = d["trade_date"] == day
        d.loc[m, ["open", "high", "low", "close"]] = d.loc[m, ["open", "high", "low", "close"]] / f
        d.loc[m, "volume"] = d.loc[m, "volume"] * f
    return d


def _intraday_frame(sym: str, days: int) -> pd.DataFrame:
    hist, live = _db_5m(sym, days), _live_5m(sym)
    if not live.empty:
        hist = hist[~hist["trade_date"].isin(set(live["trade_date"]))] if not hist.empty else hist
        hist = pd.concat([hist, live], ignore_index=True)
    if hist.empty:
        return hist
    hist["ts"] = pd.to_datetime(hist["ts"])
    hist = hist.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    return adjust_splits(hist, corp_actions.split_map(sym))


def _aggregate(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 5 or df.empty:
        return df
    d = df.copy()
    mins = d["ts"].dt.hour * 60 + d["ts"].dt.minute - SESSION_OPEN_MIN
    d["bucket"] = d["ts"].dt.normalize() + pd.to_timedelta(SESSION_OPEN_MIN + (mins // minutes) * minutes, unit="m")
    g = d.groupby("bucket", sort=True).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                           close=("close", "last"), volume=("volume", "sum"))
    out = g.reset_index().rename(columns={"bucket": "ts"})
    out["trade_date"] = out["ts"].dt.strftime("%Y-%m-%d")
    return out


def _candles_intraday(df: pd.DataFrame) -> list[dict[str, Any]]:
    t = _epoch(df["ts"]).to_numpy()
    return [{"time": int(t[i]), "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
             "volume": float(r.volume)} for i, r in enumerate(df.itertuples())]


def _daily_frame(sym: str) -> pd.DataFrame:
    d = load_daily([sym]).get(sym)
    if d is None or d.empty:
        return pd.DataFrame()
    d = d[["open", "high", "low", "close", "volume"]].copy()
    d.index = pd.to_datetime(d.index).normalize()
    live = _live_5m(sym) if sym != BENCH_NAME else pd.DataFrame()
    if not live.empty:                                              # today's bar from the live feed
        day = pd.Timestamp(live["ts"].iloc[-1]).normalize()
        d.loc[day] = [float(live["open"].iloc[0]), float(live["high"].max()), float(live["low"].min()),
                      float(live["close"].iloc[-1]), float(live["volume"].sum())]
        d = d.sort_index()
    return d


@router.get("/api/chart/{symbol}")
async def chart(symbol: str, tf: str = "5m", days: int = 0, tail: int = 0) -> dict[str, Any]:
    sym = _valid(symbol)
    tf = tf.lower() if tf.lower() in (*TF_MIN, "1w") else ("1D" if tf in ("1D", "1d") else tf)
    if tf in TF_MIN:
        if sym == BENCH_NAME:
            raise HTTPException(status_code=400, detail="the NIFTY index has daily bars only")
        df = _aggregate(_intraday_frame(sym, days or DEFAULT_DAYS[tf]), TF_MIN[tf])
        candles = _candles_intraday(df) if not df.empty else []
        prev = None
        if not df.empty:
            today = df["trade_date"].iloc[-1]
            before = df[df["trade_date"] != today]
            prev = float(before["close"].iloc[-1]) if not before.empty else None
        src = "live" if _live() else "history"
    elif tf in ("1D", "1w", "1W"):
        d = _daily_frame(sym)
        if tf.lower() == "1w" and not d.empty:
            d = d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        d = d.tail(days or (520 if tf == "1D" else 260))
        candles = [{"time": i.strftime("%Y-%m-%d"), "open": float(r.open), "high": float(r.high), "low": float(r.low),
                    "close": float(r.close), "volume": float(r.volume)} for i, r in d.iterrows()]
        prev = float(d["close"].iloc[-2]) if len(d) > 1 else None
        src = "daily"
    else:
        raise HTTPException(status_code=400, detail=f"unsupported timeframe {tf}")
    if tail:
        candles = candles[-tail:]
    return {"symbol": sym, "tf": tf if tf in TF_MIN else ("1W" if tf.lower() == "1w" else "1D"), "source": src, "live": _live(),
            "prev_close": prev, "candles": candles, "market_clock": clock.stamp()}


def _last_two_sessions() -> pd.DataFrame:
    if not MARKET_DB_PATH.exists():
        return pd.DataFrame()
    with market_db_conn(read_only=True) as con:
        return con.execute(
            """
            WITH d AS (SELECT DISTINCT trade_date FROM bars_5m ORDER BY trade_date DESC LIMIT 2),
            s AS (
              SELECT symbol, trade_date, arg_max(close, candle_close_ist) AS c, arg_min(open, candle_close_ist) AS o, SUM(volume) AS v
              FROM bars_5m WHERE trade_date IN (SELECT trade_date FROM d) GROUP BY 1, 2)
            SELECT * FROM s ORDER BY symbol, trade_date
            """
        ).df()


def _swing_map() -> dict[str, dict[str, Any]]:
    try:
        if swing_suggest.OUT_JSON.exists():
            d = json.loads(swing_suggest.OUT_JSON.read_text(encoding="utf-8"))
            return {c["symbol"]: c for c in (d.get("suggestions", []) + d.get("avoid", []))}
    except Exception:
        pass
    return {}


@router.get("/api/watchlist")
async def watchlist() -> dict[str, Any]:
    eng = _engine
    syms = list(eng.symbols)
    rows: dict[str, dict[str, Any]] = {s: {"symbol": s, "sector": eng.sector_map.get(s, ""), "ltp": None, "chg_pct": None, "volume": None} for s in syms}
    two = _last_two_sessions()
    session = None
    if not two.empty:
        session = str(two["trade_date"].max())
        for s, g in two.groupby("symbol"):
            if s not in rows:
                continue
            g = g.sort_values("trade_date")
            last = g.iloc[-1]
            prev = g.iloc[-2]["c"] if len(g) > 1 else None
            if prev is not None:
                known = corp_actions.split_map(s).get(str(last["trade_date"]))
                prev = float(prev) / (known or split_factor(float(prev), float(last["o"])))   # un-adjusted history: remove a split step
            rows[s].update(ltp=float(last["c"]), volume=float(last["v"]), prev_close=float(prev) if prev is not None else None)
    live = _live()
    if live:
        c = eng.candles
        with c._lock:
            for s in syms:
                bars = c._bars.get(s) or []
                if not bars:
                    continue
                pc = c._prev_close.get(s)
                rows[s].update(ltp=float(bars[-1]["close"]), volume=float(sum(b["volume"] for b in bars)),
                               prev_close=float(pc) if pc else rows[s].get("prev_close"))
    for r in rows.values():
        pc, ltp = r.get("prev_close"), r.get("ltp")
        r["chg_pct"] = round((ltp - pc) / pc * 100, 2) if (pc and ltp) else None
    cards = {c["symbol"]: c for c in (eng.trade_cards or [])}
    sw = _swing_map()
    for s, r in rows.items():
        c = cards.get(s)
        r["idea"] = {"side": c["side"], "conf": c.get("tb_confidence")} if c else None
        w = sw.get(s)
        r["swing"] = w.get("decision") if w else None
        ca = corp_actions.status(s)
        r["ca"] = "BLOCK" if ca["block"] else ("CAUTION" if ca["caution"] else None)
    return {"live": live, "session": session, "market_clock": clock.stamp(), "rows": list(rows.values())}


def _corp_view(sym: str) -> dict[str, Any]:
    rec = corp_actions.load().get(sym, {})
    st = corp_actions.status(sym)
    return {"block": st["block"], "caution": st["caution"], "reasons": st["reasons"], "notes": st["notes"], "events": st["events"],
            "flags": st["flags"], "news": (rec.get("news") or [])[:8], "fetched": rec.get("fetched")}


@router.get("/api/corp/{symbol}")
async def corp(symbol: str, refresh: bool = False) -> dict[str, Any]:
    sym = _valid(symbol)
    if refresh and sym != BENCH_NAME:
        await run_in_threadpool(corp_actions.update_symbol, sym)
    return {"symbol": sym, **_corp_view(sym), "market_clock": clock.stamp()}


@router.get("/api/quote/{symbol}")
async def quote(symbol: str) -> dict[str, Any]:
    sym = _valid(symbol)
    out: dict[str, Any] = {"symbol": sym, "sector": _engine.sector_map.get(sym, ""), "live": _live()}
    d = _daily_frame(sym) if sym != BENCH_NAME else load_daily([sym]).get(sym)
    if d is not None and not d.empty:
        yr = d.tail(252)
        out.update(hi52=float(yr["high"].max()), lo52=float(yr["low"].min()), avg_vol20=float(d["volume"].tail(20).mean()),
                   last_daily=str(d.index[-1].date()))
        out["prev_close_daily"] = float(d["close"].iloc[-2]) if len(d) > 1 else None
    intr = _intraday_frame(sym, 2) if sym != BENCH_NAME else pd.DataFrame()
    if not intr.empty:
        today = intr["trade_date"].iloc[-1]
        t = intr[intr["trade_date"] == today]
        prev = intr[intr["trade_date"] != today]
        tp = (t["high"] + t["low"] + t["close"]) / 3
        out.update(session=str(today), open=float(t["open"].iloc[0]), high=float(t["high"].max()), low=float(t["low"].min()),
                   ltp=float(t["close"].iloc[-1]), volume=float(t["volume"].sum()),
                   vwap=float((tp * t["volume"]).sum() / t["volume"].sum()) if t["volume"].sum() > 0 else None,
                   prev_close=float(prev["close"].iloc[-1]) if not prev.empty else out.get("prev_close_daily"))
        if out.get("prev_close"):
            out["chg_pct"] = round((out["ltp"] - out["prev_close"]) / out["prev_close"] * 100, 2)
    elif d is not None and not d.empty:
        out.update(ltp=float(d["close"].iloc[-1]), open=float(d["open"].iloc[-1]), high=float(d["high"].iloc[-1]),
                   low=float(d["low"].iloc[-1]), volume=float(d["volume"].iloc[-1]), prev_close=out.get("prev_close_daily"))
        if out.get("prev_close"):
            out["chg_pct"] = round((out["ltp"] - out["prev_close"]) / out["prev_close"] * 100, 2)
    card = next((c for c in (_engine.trade_cards or []) if c.get("symbol") == sym), None)
    if card:
        keep = ("side", "setup", "score", "entry_price", "sl_price", "target_price", "tb_confidence", "tb_er", "tb_sl_price", "tb_tp_price",
                "qty", "risk_inr", "net_rr", "rvol", "rsi")
        out["card"] = {k: card.get(k) for k in keep if k in card}
    out["corp"] = _corp_view(sym)
    w = _swing_map().get(sym)
    if w:
        out["swing"] = {"decision": w.get("decision"), "state": w.get("state"), "plan": w.get("plan"), "score": w.get("momentum_score"),
                        "avoid": w.get("avoid_reasons"), "notes": w.get("notes")}
    return out
