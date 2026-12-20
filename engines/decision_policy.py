"""Deterministic model-policy bridge for stock selection and position management."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EntryDecision:
    action: str
    confidence: str
    reason: str
    rank_score: float
    probability: float | None
    expected_r: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "confidence": self.confidence,
            "reason": self.reason,
            "rank_score": round(self.rank_score, 3),
            "probability": self.probability,
            "expected_r": self.expected_r,
        }


@dataclass(frozen=True)
class ExitDecision:
    action: str
    confidence: str
    reason: str
    proposed_sl: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "confidence": self.confidence,
            "reason": self.reason,
            "proposed_sl": round(self.proposed_sl, 2),
        }


def decide_entry(card: dict[str, Any]) -> EntryDecision:
    """Combine calibrated model evidence while leaving risk vetoes to CostTaxGate."""
    p_tb = card.get("tb_prob")
    er = card.get("tb_er")
    rank_p = card.get("ranker_prob")
    meta_p = card.get("ml_prob")
    confidence = str(card.get("tb_confidence", "LOW"))
    promotion = str(card.get("tb_gate_status", "RESEARCH_ONLY"))

    evidence = [
        p for p in (p_tb, rank_p, meta_p)
        if isinstance(p, (int, float))
    ]
    probabilities = [float(p) for p in evidence]
    consensus = sum(probabilities) / len(probabilities) if probabilities else 0.0

    tb_er = float(er) if isinstance(er, (int, float)) else -1.0
    veto = (
        confidence == "VETO"
        or promotion not in ("PASS", "RESEARCH_ONLY")
        or (p_tb is not None and float(p_tb) < 0.44)
        or (rank_p is not None and float(rank_p) < 0.45)
        or tb_er < 0.0
    )

    if veto:
        action = "NO_ENTRY"
        conf = "LOW"
        reason = "Model consensus, calibration, or expected-R gate failed"
    elif (
        promotion == "PASS"
        and confidence == "HIGH"
        and consensus >= 0.52
        and tb_er >= 0.05
    ):
        action = "ENTER"
        conf = "HIGH"
        reason = "Promoted model and ensemble consensus agree"
    elif consensus >= 0.48 and confidence in ("HIGH", "MED") and tb_er >= 0.0:
        action = "SHADOW_ENTER"
        conf = "MED"
        reason = "Positive shadow-edge; wait for promoted model"
    else:
        action = "NO_ENTRY"
        conf = "LOW"
        reason = "Insufficient model consensus or expected-R"

    return EntryDecision(
        action=action,
        confidence=conf,
        reason=reason,
        rank_score=consensus,
        probability=float(p_tb) if isinstance(p_tb, (int, float)) else None,
        expected_r=tb_er if tb_er >= -1.0 else None,
    )


def decide_exit(
    *,
    side: str,
    entry: float,
    ltp: float,
    sl: float,
    tp: float,
    r_multiple: float,
    held_minutes: float,
    mfe75_r: float | None = None,
    mae80_r: float | None = None,
    cost_breakeven: float | None = None,
    swing_stop: float | None = None,
) -> ExitDecision:
    """Return an advisory exit action without allowing any widening of stop risk."""
    side = side.upper()
    proposed = float(sl)
    r = float(r_multiple)

    if (side == "BUY" and ltp <= sl) or (side == "SELL" and ltp >= sl):
        return ExitDecision("EXIT_SL", "HIGH", "Protective stop is hit or crossed", sl)
    if (side == "BUY" and ltp >= tp) or (side == "SELL" and ltp <= tp):
        return ExitDecision("EXIT_TARGET", "HIGH", "Target is reached", sl)

    if r >= 1.5 and swing_stop is not None:
        if (side == "BUY" and float(swing_stop) > proposed) or (
            side == "SELL" and float(swing_stop) < proposed
        ):
            proposed = float(swing_stop)
        return ExitDecision("TIGHTEN_SWING", "HIGH", "Model and swing level support trailing risk", proposed)

    if r >= 1.0 and cost_breakeven is not None:
        if (side == "BUY" and float(cost_breakeven) > proposed) or (
            side == "SELL" and float(cost_breakeven) < proposed
        ):
            proposed = float(cost_breakeven)
        return ExitDecision("TIGHTEN_BREAKEVEN", "MED", "Trade reached 1R; risk can be reduced", proposed)

    if held_minutes >= 60 and r < 0.5:
        return ExitDecision("EXIT_STAGNANT", "MED", "Stagnation: no 0.5R progress after 60 minutes", proposed)

    if mae80_r is not None and mae80_r < 0.9 and r >= 0.4:
        return ExitDecision("TIGHTEN_DEFENSIVE", "MED", "Predicted adverse excursion is limited", proposed)

    return ExitDecision(
        "HOLD",
        "MED" if mfe75_r is not None and r >= 0.5 else "LOW",
        "No model or risk threshold requires a change",
        proposed,
    )
