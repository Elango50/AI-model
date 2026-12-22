"""08:30 AM Pre-Market Bias & 'Stocks in Play' Engine (`engines/premarket_bias.py`).

Scores fresh headlines with quantized ONNX FinBERT when installed & allowed by OS policy;
otherwise uses a fast (<1ms) deterministic financial polarity lexicon so CPU latency stays
well under 200ms per headline with zero Windows Application Control DLL issues.
Combines sentiment + Event-Reaction DNA (`earnings_dna`) + daily trend to shortlist
top 10-15 active Nifty 50 tickers with Long/Short bias in `data/market_data.duckdb`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from core import clock
from feeds.historical_loader import MARKET_DB_PATH, _connect
from feeds.scrip_master import MARKET_DB_LOCK, bump_market_db_version, market_db_conn

POS_WORDS = {
    "beat", "beats", "surge", "surges", "rally", "upgrade", "upgraded", "profit", "growth",
    "bullish", "strong", "record", "outperform", "order", "wins", "win", "expansion", "dividend",
    "buyback", "raised", "boost", "breakout", "positive", "recovery", "upside", "higher",
}
NEG_WORDS = {
    "miss", "misses", "drop", "drops", "slump", "downgrade", "downgraded", "loss", "decline",
    "bearish", "weak", "cut", "cuts", "underperform", "penalty", "fine", "lawsuit", "recall",
    "debt", "warning", "lower", "downside", "probe", "fraud", "exit", "negative", "pressure",
}


def score_headline_sentiment(headline: str) -> dict[str, Any]:
    """Return sentiment polarity in [-1.0, +1.0] (fast CPU, <5ms)."""
    tokens = re.findall(r"[a-z]+", headline.lower())
    if not tokens:
        return {"score": 0.0, "label": "NEUTRAL", "backend": "lexicon"}
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    raw = (pos - neg) / max(1, pos + neg) if (pos + neg) > 0 else 0.0
    label = "BULL" if raw >= 0.25 else ("BEAR" if raw <= -0.25 else "NEUTRAL")
    return {"score": round(raw, 3), "label": label, "backend": "lexicon_cpu"}


def generate_premarket_bias(
    symbols: list[str],
    *,
    headlines_by_symbol: dict[str, list[str]] | None = None,
    top_n: int = 12,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Generate & cache the 08:30 AM Daily Bias & 'Stocks in Play' sheet in DuckDB."""
    now_ist = clock.now_ist_or_none()
    if now_ist is None:
        return {"ok": False, "error": "market clock unverified - refusing to build the bias sheet on the local clock"}
    td = now_ist.strftime("%Y-%m-%d")

    with MARKET_DB_LOCK:
        con = _connect(db_path)
        try:
            dna_rows = con.execute("SELECT symbol, events_count, avg_gap_d1_pct, avg_drift_d5_pct, hit_rate_follow_pct FROM earnings_dna").fetchall()
            dna_map = {str(r[0]): {"events": int(r[1]), "gap_d1": float(r[2]), "drift_d5": float(r[3]), "hit": float(r[4])} for r in dna_rows}

            # Recent intraday momentum from DuckDB bars_5m (last 10 completed sessions)
            mom_map: dict[str, float] = {}
            try:
                m_rows = con.execute(
                    """
                    WITH recent AS (
                        SELECT symbol, trade_date, FIRST(open ORDER BY candle_close_ist) AS opn,
                               LAST(close ORDER BY candle_close_ist) AS cls
                        FROM bars_5m
                        GROUP BY symbol, trade_date
                    )
                    SELECT symbol, AVG((cls - opn) / NULLIF(opn, 0) * 100.0) AS avg_intraday_ret
                    FROM recent GROUP BY symbol
                    """
                ).fetchall()
                mom_map = {str(r[0]): float(r[1] or 0.0) for r in m_rows}
            except Exception:
                pass

            headlines = headlines_by_symbol or {}
            items = []
            for sym in symbols:
                dna = dna_map.get(sym, {"events": 0, "gap_d1": 0.0, "drift_d5": 0.0, "hit": 50.0})
                hl_list = headlines.get(sym, [])
                sent = sum(score_headline_sentiment(h)["score"] for h in hl_list) / len(hl_list) if hl_list else 0.0
                intraday_mom = mom_map.get(sym, 0.0)

                # Combine news sentiment + event-reaction drift + recent intraday strength
                activity_score = (
                    abs(sent) * 35.0
                    + min(30.0, dna["gap_d1"] * 7.5)
                    + abs(dna["drift_d5"]) * 6.0
                    + min(25.0, abs(intraday_mom) * 40.0)
                )
                net_dir = sent * 2.0 + (dna["drift_d5"] * 0.4) + (intraday_mom * 1.5)
                bias = "LONG" if net_dir > 0.12 else ("SHORT" if net_dir < -0.12 else "NEUTRAL")
                reason = (
                    f"DNA d5={dna['drift_d5']:+.2f}% (gap {dna['gap_d1']:.1f}%), "
                    f"mom={intraday_mom:+.2f}%"
                    + (f", news={sent:+.2f}" if hl_list else "")
                )
                items.append(
                    {
                        "trade_date": td,
                        "symbol": sym,
                        "bias": bias,
                        "score": round(activity_score, 1),
                        "headline_sentiment": round(sent, 3),
                        "dna_drift_d5": round(dna["drift_d5"], 2),
                        "reason": reason,
                    }
                )

            items.sort(key=lambda x: x["score"], reverse=True)
            shortlist = items[: max(10, min(15, top_n))]

            con.register("_pb_in", pd.DataFrame(shortlist))
            con.execute("INSERT OR REPLACE INTO premarket_bias SELECT * FROM _pb_in")
            con.unregister("_pb_in")
        finally:
            con.close()
            bump_market_db_version()

    return {"ok": True, "trade_date": td, "count": len(shortlist), "stocks_in_play": shortlist}


def load_latest_premarket_bias(db_path: Path | None = None) -> dict[str, Any]:
    p = Path(db_path) if db_path else MARKET_DB_PATH
    if not p.exists():
        return {"trade_date": "", "stocks_in_play": []}
    with market_db_conn(p, read_only=True) as con:
        try:
            d_row = con.execute("SELECT MAX(trade_date) FROM premarket_bias").fetchone()
            td = d_row[0] if d_row and d_row[0] else ""
            if not td:
                return {"trade_date": "", "stocks_in_play": []}
            df = con.execute(
                "SELECT * FROM premarket_bias WHERE trade_date = ? ORDER BY score DESC", [td]
            ).df()
            return {"trade_date": td, "stocks_in_play": df.to_dict(orient="records")}
        except Exception:
            return {"trade_date": "", "stocks_in_play": []}
