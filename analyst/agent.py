"""Analyst: tools -> facts -> code-decided verdict -> optional local LLM wording -> validator -> fallback template.

Contract (docs/ARCHITECTURE.md section 5): advisory only; cannot place/modify/cancel orders or change limits; every number in
free text must trace to a tool fact; verdict is decided by CODE (the LLM only words the explanation) and is never more bullish
than the system's own decision/evidence; abstains (SKIP/WATCH/PAPER_ONLY) by default; reports base rates, costs, worst case."""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from core.config import OllamaConfig
from . import tools

FORBIDDEN = re.compile(r"\b(guarantee[sd]?|sure[- ]?shot|risk[- ]?free|will (?:rise|go up|reach|rally)|can'?t lose|certain(?:ly)? to)\b", re.I)
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def decide(f: dict, evidence: dict) -> tuple[str, list[str]]:
    """Verdict from code. Order of precedence: SKIP < WATCH < PAPER_ONLY < ELIGIBLE (ELIGIBLE needs promotion + scoreboard)."""
    why: list[str] = []
    if f["decision"] == "AVOID":
        return "SKIP", ["The system flagged this idea as AVOID."]
    if f["quantity"] < 1:
        return "SKIP", ["Position size rounds to zero shares at the current capital and risk budget."]
    rr = f["net_rr_after_cost"]
    if rr < 1.2:
        return "SKIP", [f"After costs the reward-to-risk is only {rr}, below 1.2."]
    verdict = "PAPER_ONLY"
    if rr < 1.4:
        verdict = "WATCH"
        why.append(f"After costs the reward-to-risk is {rr}, marginal (below 1.4).")
    if f["decision"] == "WATCH_TRIGGER":
        verdict = "WATCH"
        why.append("The breakout has not triggered yet; nothing to act on until the close confirms it.")
    if verdict == "PAPER_ONLY" and evidence.get("promoted") and evidence.get("scoreboard_status") == "BEATS_BASELINES":
        verdict = "ELIGIBLE"
    if verdict != "ELIGIBLE":
        if not evidence.get("promoted"):
            why.append("No swing strategy has passed the out-of-sample promotion gate, so ideas are for paper trading or minimum size only.")
        if evidence.get("scoreboard_status") != "BEATS_BASELINES":
            why.append(f"Forward scoreboard status: {evidence.get('scoreboard_status', 'unknown')}.")
    return verdict, why


def build_facts(card: dict, regime: dict | None, evidence: dict) -> dict[str, Any]:
    f: dict[str, Any] = tools.card_facts(card, regime)
    f.update(tools.base_rates())
    f.update(tools.stock_history(card["symbol"]))
    f.update(tools.analog_spread(card["symbol"]))
    if "own_worst_1d_move_pct" in f:
        f["worst_gap_loss_inr"] = round(f["quantity"] * f["entry_limit"] * abs(f["own_worst_1d_move_pct"]) / 100, 0)
    f["promoted"] = bool(evidence.get("promoted"))
    f["scoreboard_status"] = evidence.get("scoreboard_status", "unknown")
    return f


def template(f: dict, verdict: str, why: list[str]) -> dict[str, Any]:
    risks = [f"If the stop is hit you lose about INR {f['risk_inr']:.0f} plus costs (stop {f['stop_distance_pct']}% below entry)."]
    if "worst_gap_loss_inr" in f:
        risks.append(f"An overnight gap through the stop is possible: this stock's worst one-day move in 3 years was {f['own_worst_1d_move_pct']}%, "
                     f"which on this position would be about INR {f['worst_gap_loss_inr']:.0f}.")
    if "analog_adverse_move_q20_pct" in f:
        risks.append(f"In similar past situations the price fell {abs(f['analog_adverse_move_q20_pct'])}% or more at some point within {int(f['time_stop_sessions'])} sessions about 1 time in 5.")
    base = (f"For comparison, an average Nifty 100 stock over {int(f['time_stop_sessions'])} sessions returned {f['all_members_10d_mean_net_pct']}% after costs "
            f"and rose {f['all_members_10d_win_rate_pct']}% of the time.") if "all_members_10d_mean_net_pct" in f and "all_members_10d_win_rate_pct" in f else ""
    headline = {"SKIP": "Skip this idea.", "WATCH": "Watch only; do not act yet.", "PAPER_ONLY": "Paper-trade only; no proven edge.",
                "ELIGIBLE": "Eligible under the current evidence rules."}[verdict]
    return {"headline": headline, "summary": (" ".join(why) + " " + base).strip(), "risks": risks,
            "what_would_change": ["The forward scoreboard beating equal-weight and random picks over 100 resolved ideas.",
                                  "A confirmed close above the breakout level on higher volume." if f["decision"] == "WATCH_TRIGGER" else "A better reward-to-risk after costs."]}


def numbers_ok(text: str, f: dict, cites: list[dict]) -> list[str]:
    """Numbers in free text that do not trace to a tool fact (or a cited snippet date). Empty list = valid."""
    allowed: list[float] = []
    for v in f.values():
        if isinstance(v, (int, float)):
            allowed.append(float(v))
    str_pool = " ".join(str(v) for v in f.values() if isinstance(v, str))
    bad = []
    for m in NUM.findall(text):
        x = float(m)
        if abs(x) <= 10 and float(int(x)) == x:
            continue
        if any(abs(x - a) <= max(0.051, abs(a) * 0.006) or abs(abs(x) - abs(a)) <= max(0.051, abs(a) * 0.006) for a in allowed):
            continue
        if m in str_pool:
            continue
        bad.append(m)
    return bad


def llm_words(f: dict, verdict: str, why: list[str], cites: list[dict], cfg: OllamaConfig) -> dict | None:
    facts = {k: v for k, v in f.items() if not isinstance(v, (list, dict))}
    sys_p = ("You explain a trading idea to its owner in plain English. You do NOT decide: the verdict is given. Use ONLY numbers from FACTS. "
             "Never promise outcomes, never say buy or sell, mention costs and that evidence is limited. Reply with JSON only: "
             '{"summary": "2-3 sentences", "risks": ["..", ".."], "what_would_change": [".."], "cites": ["K1"]}')
    user = json.dumps({"VERDICT": verdict, "REASONS": why, "FACTS": facts, "SOURCES": [{"id": c["id"], "snippet": c["snippet"][:200]} for c in cites]})
    try:
        r = httpx.post(f"{cfg.base_url.rstrip('/')}/api/chat", timeout=cfg.timeout_sec + 60, json={
            "model": cfg.model, "stream": False, "format": "json", "keep_alive": cfg.keep_alive or "2m",
            "options": {"temperature": 0.2, "num_predict": 350},
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return json.loads(r.json()["message"]["content"])
    except Exception:
        return None


def explain(card: dict, regime: dict | None, evidence: dict, cfg: OllamaConfig | None = None, use_llm: bool = True) -> dict[str, Any]:
    f = build_facts(card, regime, evidence)
    verdict, why = decide(f, evidence)
    cites = tools.retrieve(["risk of ruin position sizing stop loss", "breakout false breakout", f"{card.get('state', '')} {card['symbol']} swing trade entry"], k=1)
    out = template(f, verdict, why)
    llm_used, note = False, "template (no local model used)"
    if use_llm and cfg is not None and cfg.enabled:
        w = llm_words(f, verdict, why, cites, cfg)
        if w is None:
            note = "local model unavailable; used template"
        else:
            text = " ".join([str(w.get("summary", ""))] + [str(x) for x in w.get("risks", [])] + [str(x) for x in w.get("what_would_change", [])])
            bad = numbers_ok(text, f, cites)
            ids = {c["id"] for c in cites}
            if bad or FORBIDDEN.search(text) or not w.get("summary") or not set(map(str, w.get("cites", []))) <= ids:
                note = "model output rejected by validator (untraceable numbers/promises); used template"
            else:
                out.update({"summary": str(w["summary"]), "risks": [str(x) for x in w.get("risks", [])] or out["risks"],
                            "what_would_change": [str(x) for x in w.get("what_would_change", [])] or out["what_would_change"]})
                llm_used, note = True, f"worded by local model {cfg.model}; numbers validated"
    return {"symbol": card["symbol"], "verdict": verdict, "reasons": why, **out,
            "base_rate": {k: f[k] for k in f if k.startswith("all_members") or k == "base_rate_samples"},
            "evidence": {"promoted": f["promoted"], "scoreboard_status": f["scoreboard_status"]},
            "facts": {k: v for k, v in f.items() if not k.startswith("all_members")}, "sources": cites,
            "llm_used": llm_used, "llm_note": note, "advisory_only": True,
            "disclaimer": "Decision support, not advice. No swing strategy has shown an out-of-sample edge net of costs. The analyst cannot place orders."}
