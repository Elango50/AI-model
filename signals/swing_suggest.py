"""Daily swing suggestions for the NIFTY-100 universe (CNC, 2-10 sessions).

Pipeline: market direction gate -> momentum screen -> breakout detection -> pre-trade false-breakout model ->
company-context veto -> pre-committed entry/stop/target -> cost-aware sizing. Output is a ranked card list for the
Swing tab. Cards carry validation status; nothing is cleared for AUTO unless a swing strategy is PROMOTED.

    python -m signals.swing_suggest [--refresh] [--capital 100000] [--no-context]
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime

from core import clock
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytz
import yaml

from execution import portfolio_risk
from research import dq as dq_mod
from research.universe import swing_universe
from research.costs import CostModel
from research.data import BENCH_NAME, EXTRAS, load_daily, refresh_recent
from research.false_breakout import FEATURES, build_events, event_features
from research.strategies import market_context, prepare
from ops import outcomes
from ops.model_registry import current_champion
from ops.store import Store
from . import corp_actions, tradability
from . import book_rules
from .context import fetch_context, veto_reasons

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "data" / "suggestions" / "swing_latest.json"
OUT_MD = ROOT / "reports" / "swing_suggestions.md"
IST = pytz.timezone("Asia/Kolkata")
ADV_PART_PCT = portfolio_risk.limits()["max_adv_participation_pct"]
RISK_PCT, MAX_POS_PCT, STOP_BUF_ATR, MAX_RISK_ATR, CHASE_ATR, RR, HOLD = 0.5, 15.0, 0.5, 2.5, 0.2, 2.0, 10


def _capital() -> float:
    try:
        cfg = yaml.safe_load((ROOT / "config" / "trading_config.yaml").read_text(encoding="utf-8"))
        return float(cfg["capital"]["total_capital"])
    except Exception:
        return 100_000.0


def _validation_status() -> dict:
    try:
        reg = json.loads((ROOT / "models" / "strategy_registry.json").read_text(encoding="utf-8"))
        promoted = [n for n, r in reg["strategies"].items() if r["verdict"] == "PROMOTED"]
    except Exception:
        promoted = []
    if promoted:
        return {"status": "PROMOTED", "strategies": promoted}
    return {"status": "UNVALIDATED", "note": "No swing strategy has passed the out-of-sample promotion gate. "
            "Cards are research ideas: paper-trade or use minimum size."}


def _drop_partial_bar(data: dict[str, pd.DataFrame]) -> str | None:
    now = clock.now_ist()
    last = max(d.index[-1] for d in data.values())
    if last.date() >= now.date() and (now.hour, now.minute) < (15, 45):
        for k, d in data.items():
            if d.index[-1] == last:
                data[k] = d.iloc[:-1]
        return f"dropped incomplete bar {last.date()}"
    return None


def _align_asof(data: dict[str, pd.DataFrame], skip: set[str], min_cov: float = 0.8) -> str | None:
    """Pick the as-of date every series can share. Yahoo sometimes lacks a day for the benchmark and a slice of
    stocks (or leaves a stale half-filled row); requiring every last bar to be identical then silently dropped most
    of the universe. Use the latest benchmark date covered by >= min_cov of the stocks and cut all frames there."""
    bench = data[BENCH_NAME]
    stocks = {k: d for k, d in data.items() if k not in skip}
    n = len(stocks)
    chosen = None
    for dt in bench.index[::-1][:10]:
        if sum(dt in d.index for d in stocks.values()) / max(1, n) >= min_cov:
            chosen = dt
            break
    if chosen is None:
        return None
    latest = max(d.index[-1] for d in stocks.values())
    msgs = []
    if chosen < latest:
        msgs.append(f"data gap: benchmark/most stocks end {chosen.date()} while some bars run to {latest.date()}; using {chosen.date()}")
    for k in data:
        data[k] = data[k][data[k].index <= chosen]
    lacking = [k for k in stocks if data[k].empty or data[k].index[-1] != chosen]
    if lacking:
        msgs.append(f"{len(lacking)} symbols lack a {chosen.date()} bar and are skipped")
    return "; ".join(msgs) or None


def _round_tick(x: float) -> float:
    return round(round(x / 0.05) * 0.05, 2)


def build(capital: float, refresh: bool, with_context: bool, top_n: int = 25, store: Store | None = None, progress=None) -> dict:
    store = store or Store()
    say = progress or (lambda m: None)
    say("loading prices and market context…")
    uni = swing_universe()
    sectors = {u.symbol: u.sector for u in uni}
    symbols = [u.symbol for u in uni]
    if refresh:
        print("incremental refresh:", refresh_recent(symbols))
    data = load_daily(symbols)
    note = _drop_partial_bar(data)
    gap_note = _align_asof(data, {BENCH_NAME, *EXTRAS})
    note = "; ".join(x for x in (note, gap_note) if x) or None
    dq = dq_mod.check_all(data, {BENCH_NAME, *EXTRAS})
    store.put("data_quality", dq)
    bad = set(dq["exclude"])
    bench = data[BENCH_NAME]["close"]
    ctx = market_context(data)
    asof = bench.index[-1]
    skip = {BENCH_NAME, *EXTRAS}
    feats = {s: prepare(d, bench, ctx) for s, d in data.items() if s not in skip and s not in bad and len(d) > 300 and d.index[-1] == asof}
    r = ctx.loc[asof]
    regime = {k: bool(r[k]) for k in ("nifty_up", "nifty_strong", "spx_ok", "vix_ok", "mkt_full")}
    regime.update(vix=round(float(r["vix_level"]), 1), nifty_ret20_pct=round(float(r["nifty_ret20"]) * 100, 1))
    try:
        from research import gap_model
        regime["expected_gap"] = gap_model.predict_next()      # structural: US/Asia/crude/FX since the Indian close
    except Exception as e:                                       # informational only: never block suggestions
        regime["expected_gap"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        from . import book_rules
        ms = book_rules.market_score(data[BENCH_NAME]).iloc[-1]
        book_market = {"stance": str(ms["stance"]), "score": int(ms["score"]), "weekly_ma_up": bool(ms["wk_up"]),
                       "ma17_up": bool(ms["d17_up"]), "macd_up": bool(ms["macd_up"]), "adx": round(float(ms["adx"]), 1)}
    except Exception as e:
        book_market = {"stance": "NET_LONG", "error": f"{type(e).__name__}: {e}"}
    regime["book_market"] = book_market
    size_mult = 1.0 if regime["mkt_full"] else (0.5 if regime["nifty_up"] else 0.0)
    regime["size_multiplier"] = size_mult
    regime["stance"] = ("FULL: with the market" if size_mult == 1.0 else
                        "HALF SIZE: NIFTY up but global/VIX cue not confirming" if size_mult == 0.5 else
                        "STAND ASIDE: NIFTY not in uptrend, no new longs")

    breadth = float(np.mean([float(f["close"].iloc[-1] > f["sma50"].iloc[-1]) for f in feats.values()]))
    say("rebuilding breakout events for the false-breakout model…")
    ev, _ = build_events()
    done = ev[(ev["resolve_date"] <= asof) & (ev["resolve_date"] >= asof - pd.Timedelta(days=30))]
    recent_false = float(done["false_bo"].mean()) if len(done) >= 20 else float(ev["false_bo"].mean())
    champ = current_champion()
    if champ is None:
        raise RuntimeError("no false-breakout model available: run Sync with 'retrain' enabled")
    booster = lgb.Booster(model_file=champ["model_path"])
    rep = champ["report"]
    cutoff = rep.get("live_cutoff") or 0.35
    resolved = outcomes.resolve(store, data)

    rows = []
    for s, f in feats.items():
        x = f.iloc[-1]
        if not (x["close"] > x["sma50"] > x["sma200"]) or not bool(x["liquid"]) or not np.isfinite(x["atr14"]):
            continue
        c = f["close"]
        rows.append({"sym": s, "r20": c.pct_change(20).iloc[-1], "r60": x["ret60"], "r120": c.pct_change(120).iloc[-1],
                     "rs60": x["rs60"], "d52": c.iloc[-1] / c.rolling(252).max().iloc[-1] - 1})
    if not rows:
        return {"error": "no eligible stocks"}
    t = pd.DataFrame(rows).dropna()
    for k in ("r20", "r60", "r120", "rs60"):
        t[k + "_p"] = t[k].rank(pct=True)
    t["score"] = (0.2 * t.r20_p + 0.3 * t.r60_p + 0.2 * t.r120_p + 0.3 * t.rs60_p) * 100
    t = t.sort_values("score", ascending=False)
    cand = t.head(top_n)

    say("fetching company context (results dates, headlines) for %d candidates…" % len(cand))
    cctx = fetch_context(cand["sym"].tolist()) if with_context else {}
    series, deny = tradability.series_map(), tradability.restricted()
    say("scoring candidates and building trade plans…")
    cards, watch = [], []
    for _, row in cand.iterrows():
        s = row["sym"]
        f = feats[s]
        x = f.iloc[-1]
        atr, close, lvl = float(x["atr14"]), float(x["close"]), float(x["hh20"])
        triggered = close > lvl + 0.1 * atr
        dist_pct = (lvl / close - 1) * 100
        near = (not triggered) and dist_pct <= 2.0
        if not (triggered or near):
            continue
        reasons_avoid, notes = [], []
        if size_mult == 0.0:
            reasons_avoid.append("market not in uptrend")
        ex = event_features(f, np.array([len(f) - 1]))
        ex["breadth50"], ex["recent_false_rate"] = breadth, recent_false
        p_false = float(booster.predict(ex[FEATURES].astype(float))[0]) if triggered else None
        if triggered and p_false > cutoff:
            reasons_avoid.append(f"likely false breakout (P(false)={p_false:.2f} > {cutoff:.2f})")
        if x["rsi14"] > 75 or close > x["sma50"] * 1.25:
            reasons_avoid.append("overextended (RSI>75 or >25% above SMA50)")
        cx = cctx.get(s, {})
        reasons_avoid += veto_reasons(cx)
        ca = corp_actions.status(s)
        reasons_avoid += ["corporate action: " + r for r in ca["reasons"]]
        notes += ca["notes"]
        t_veto, t_notes = tradability.check(s, f, series, deny, cx.get("ex_div_in_days") if cx else None, HOLD)
        reasons_avoid += t_veto
        notes += t_notes
        vol_ratio = float(x["vol_ratio"]) if np.isfinite(x["vol_ratio"]) else float("nan")
        if triggered and not (vol_ratio >= 1.5):
            notes.append(f"volume {vol_ratio:.1f}x avg (<1.5x): weak confirmation")
        if triggered and x["close_loc"] < 0.7:
            notes.append("closed in lower part of bar: weak close")
        trigger = lvl + 0.25 * atr
        entry = _round_tick((close if triggered else trigger) + CHASE_ATR * atr)   # max-chase limit
        stop = _round_tick(lvl - STOP_BUF_ATR * atr)
        risk = entry - stop
        if risk <= 0 or risk > MAX_RISK_ATR * atr:
            reasons_avoid.append(f"too far above structure (risk {risk/atr:.1f} ATR > {MAX_RISK_ATR})")
        target = _round_tick(entry + RR * risk)
        risk_budget = capital * RISK_PCT / 100 * size_mult
        adv_sh = float(f["volume"].rolling(20).mean().iloc[-1])
        adv_cap = int(math.floor(adv_sh * ADV_PART_PCT / 100)) if np.isfinite(adv_sh) else 0
        qty0 = int(min(math.floor(risk_budget / risk) if risk > 0 else 0, math.floor(capital * MAX_POS_PCT / 100 / entry)))
        qty = min(qty0, adv_cap)
        if qty < qty0:
            notes.append(f"size capped to {qty} sh = {ADV_PART_PCT:g}% of 20d avg volume (liquidity)")
        if qty < 1 and size_mult > 0:
            reasons_avoid.append("1 share exceeds risk budget at this capital")
        cm = CostModel.cnc(notional=max(qty, 1) * entry)
        cost_inr = cm.total_fraction() * max(qty, 1) * entry
        net_rr = ((target - entry) * qty - cost_inr) / ((risk * qty) + cost_inr) if qty else 0.0
        if qty and net_rr < 1.4:
            notes.append(f"cost-marginal: net R:R {net_rr:.2f} after ~INR {cost_inr:.0f} costs (small risk budget; consider more capital per trade)")
        try:
            pb = book_rules.playbook(book_rules.add_indicators(data[s]), book_market)
            pb["note"] = ("Book playbook agrees" if pb["allowed"] else
                          "Book playbook does NOT confirm (mode %s, market %s)" % (pb["mode"], pb["market_stance"]))
            pb["status"] = "ADVISORY: book rules failed the promotion test (best +0.06R); do not override the model/vetoes"
            notes.append(pb["note"] + f" [{pb['mode']}/{pb['stage']}, ADX {pb['adx']}]")
        except Exception as e:
            pb = {"error": f"{type(e).__name__}: {e}"}
        decision = "AVOID" if reasons_avoid else ("TAKE_AT_OPEN" if triggered else "WATCH_TRIGGER")
        card = {
            "symbol": s, "sector": sectors.get(s, "OTHER"), "decision": decision, "state": "BREAKOUT_TRIGGERED" if triggered else "NEAR_BREAKOUT",
            "momentum_score": round(float(row["score"]), 1), "close": round(close, 2), "breakout_level": round(lvl, 2),
            "pct_to_level": round(dist_pct, 2), "ret60_pct": round(float(row["r60"]) * 100, 1), "rs60_pct": round(float(row["rs60"]) * 100, 1),
            "from_52w_high_pct": round(float(row["d52"]) * 100, 1), "rsi14": round(float(x["rsi14"]), 1),
            "volume_ratio": None if not np.isfinite(vol_ratio) else round(vol_ratio, 2),
            "p_false_breakout": None if p_false is None else round(p_false, 3),
            "plan": {"type": "limit at next open (max chase %.1f ATR)" % CHASE_ATR if triggered else
                     f"only if it CLOSES above {trigger:.2f} with volume >=1.5x and close in top 30% of bar; then limit next open",
                     "entry_limit": entry, "stop_loss": stop, "target": target, "time_stop_sessions": HOLD,
                     "qty": qty, "risk_inr": round(qty * risk, 0), "capital_used_inr": round(qty * entry, 0),
                     "est_cost_inr": round(cost_inr, 0), "net_rr_after_cost": round(net_rr, 2),
                     "exit_rule": "stop and target are fixed at entry; send the protective stop to the broker with the entry"},
            "playbook": pb, "avoid_reasons": reasons_avoid, "notes": notes, "corp_action": ({"events": ca["events"], "flags": ca["flags"]} if (ca["block"] or ca["caution"]) else None),
            "context": {k: cx for k, cx in cx.items() if k in ("next_earnings", "earnings_in_days", "ex_div_in_days", "sentiment_shadow", "rev_growth_yoy_pct", "profit_growth_yoy_pct", "headlines")} if cx else "not fetched",
        }
        (cards if decision != "AVOID" else watch).append(card)
    cards.sort(key=lambda c: (c["decision"] != "TAKE_AT_OPEN", -c["momentum_score"]))
    out = {"generated_at": clock.stamp(), "data_asof": str(asof.date()), "data_note": note,
           "universe": "NIFTY 100 only", "capital": capital, "risk_per_trade_pct": RISK_PCT, "regime": regime,
           "validation": _validation_status(), "model": {"false_breakout_cutoff": cutoff, "recent_false_rate_30d": round(recent_false, 3),
                                                          "breadth50": round(breadth, 3), "oos_auc": round(rep.get("mean_oos_auc", 0), 3)},
           "suggestions": cards, "avoid": watch,
           "eligible_uptrend_liquid": int(len(t)), "data_quality": {k: dq[k] for k in ("checked", "failed", "exclude")}, "disclaimer": "Research output, not investment advice. Context layers (news, results, fundamentals) are live-only and unvalidated."}
    out["model"]["version"] = champ["version"]
    out["health"] = outcomes.model_health(store, cutoff, data_asof=str(asof.date()))
    store.put("model_health", out["health"])
    out["drift"] = outcomes.feature_drift(ev, FEATURES[:-2], asof)
    out["outcomes_resolved_now"] = resolved
    out["logged"] = outcomes.log_suggestions(store, out, champ["version"])
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    OUT_MD.write_text(render_md(out), encoding="utf-8")
    return out


def render_md(o: dict) -> str:
    L = [f"# Swing suggestions (NIFTY 100) - data as of {o['data_asof']}", "",
         f"**Stance:** {o['regime']['stance']} (VIX {o['regime']['vix']}, NIFTY 20d {o['regime']['nifty_ret20_pct']}%, "
         f"S&P gate {'ok' if o['regime']['spx_ok'] else 'RISK-OFF'}).", f"**Model health:** {o['health']['status']} ({o['health'].get('detail','')}); drift {o['drift']['status']}.", f"**Validation:** {o['validation']['status']}. {o['validation'].get('note','')}", "",
         "| Decision | Stock | State | Close | Level | Entry<= | Stop | Target | Qty | Risk INR | Net R:R | P(false) | Notes |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in o["suggestions"]:
        p = c["plan"]
        L.append(f"| {c['decision']} | {c['symbol']} | {c['state']} | {c['close']} | {c['breakout_level']} | {p['entry_limit']} | {p['stop_loss']} | "
                 f"{p['target']} | {p['qty']} | {p['risk_inr']:.0f} | {p['net_rr_after_cost']} | {c['p_false_breakout']} | {'; '.join(c['notes'])} |")
    L += ["", "## Avoided"] + [f"- **{c['symbol']}** ({c['state']}): " + "; ".join(c["avoid_reasons"]) for c in o["avoid"]]
    L += ["", f"_{o['disclaimer']}_"]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--capital", type=float, default=None)
    ap.add_argument("--no-context", action="store_true")
    a = ap.parse_args()
    res = build(a.capital or _capital(), a.refresh, not a.no_context)
    print(OUT_MD.read_text(encoding="utf-8"))
