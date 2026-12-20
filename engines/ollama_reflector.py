"""Optional Local Ollama Checklist Veto & Weekly Post-Mortem Reflector (`engines/ollama_reflector.py`).

Uses `qwen3:4b` with `keep_alive="2m"` strictly on candidates that already passed CostTaxGate.
When Ollama is offline/uninstalled, degrades gracefully to deterministic checklist scoring
and SQLite quantitative post-mortem lessons (never blocks live trading).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from core.state_ledger import StateLedger


class OllamaReflector:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", model: str = "qwen3:4b", keep_alive: str = "2m", timeout_sec: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive
        self.timeout_sec = timeout_sec

    def _call_ollama(self, prompt: str) -> tuple[bool, str]:
        try:
            r = httpx.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False, "keep_alive": self.keep_alive},
                timeout=self.timeout_sec,
            )
            r.raise_for_status()
            return True, str(r.json().get("response", "")).strip()
        except Exception:
            return False, ""

    def checklist_veto(self, card: dict[str, Any]) -> dict[str, Any]:
        """Optional qualitative veto strictly AFTER CostTaxGate approval."""
        prompt = (
            f"Trade card: {card.get('side')} {card.get('symbol')} | RVOL {card.get('rvol')} | "
            f"Friction {card.get('friction_to_gross_pct')}% | Net R:R {card.get('net_pre_tax_rr')}:1 | "
            f"Twin WR {card.get('twin_win_rate_pct', 50)}%. Reply APPROVE or VETO plus 1 short reason."
        )
        ok, resp = self._call_ollama(prompt)
        if not ok:
            return {"veto": False, "backend": "deterministic_offline", "note": "Ollama offline — rule/tax gate authoritative"}
        is_veto = resp.upper().startswith("VETO")
        return {"veto": is_veto, "backend": f"ollama:{self.model}", "note": resp[:180]}

    def run_weekly_postmortem(self, ledger: StateLedger, now_dt: datetime) -> dict[str, Any]:
        """Audit SQLite speculative_ledger Predicted-vs-Actual PnL & slippage drift."""
        rows = ledger.recent_ledger(limit=100)
        fy = ledger.fy_summary()
        n = len(rows)
        if n == 0:
            summary = "No closed trades in speculative_ledger yet — complete Paper or Live trades to build drift analytics."
            lid = ledger.save_lesson(f"WK-{now_dt.strftime('%Y-%W')}", 0, 0.0, 0.0, summary, now_dt)
            return {"ok": True, "lesson_id": lid, "trades_analyzed": 0, "summary": summary, "backend": "sqlite_quant"}

        avg_drift = sum(float(r["actual_slippage"]) - float(r["pred_slippage"]) for r in rows) / n
        net_pnl = sum(float(r["net_pre_tax_pnl"]) for r in rows)
        avg_held = sum(float(r["held_minutes"]) for r in rows) / n
        fallback_txt = (
            f"Analyzed {n} trades | Net Pre-Tax ₹{net_pnl:+.2f} | Post-Tax ₹{fy['net_post_tax_pnl']:+.2f} | "
            f"Avg Slippage Drift ₹{avg_drift:+.2f}/trd | Avg Hold {avg_held:.1f}m | "
            + ("Slippage above model: widen limit buffer or lower chase." if avg_drift > 10 else "Slippage within modeled 0.03%/leg budget.")
        )

        ok, llm_txt = self._call_ollama(
            f"Summarize trading desk post-mortem in 2 concise bullets: {fallback_txt}"
        )
        summary = llm_txt if ok and llm_txt else fallback_txt
        lid = ledger.save_lesson(
            f"WK-{now_dt.strftime('%Y-%W')}",
            n,
            avg_drift,
            net_pnl,
            summary,
            now_dt,
        )
        return {
            "ok": True,
            "lesson_id": lid,
            "trades_analyzed": n,
            "avg_slippage_drift": round(avg_drift, 2),
            "net_pnl": round(net_pnl, 2),
            "summary": summary,
            "backend": f"ollama:{self.model}" if ok else "sqlite_quant",
        }
