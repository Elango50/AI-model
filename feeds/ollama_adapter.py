"""Optional asynchronous Ollama adapter for EOD commentary (never on the live tick path)."""
from __future__ import annotations

from typing import Any

import httpx

from core.config import OllamaConfig


class OllamaAdapter:
    def __init__(self, cfg: OllamaConfig):
        self.cfg = cfg

    async def status(self) -> dict[str, Any]:
        if not self.cfg.enabled:
            return {"available": False, "state": "disabled", "model": self.cfg.model, "models": []}
        url = f"{self.cfg.base_url.rstrip('/')}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(url)
                r.raise_for_status()
                data = r.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return {
                "available": True,
                "state": "online",
                "base_url": self.cfg.base_url,
                "model": self.cfg.model,
                "model_present": self.cfg.model in models,
                "models": models,
            }
        except Exception:
            return {
                "available": False,
                "state": "offline",
                "base_url": self.cfg.base_url,
                "model": self.cfg.model,
                "model_present": False,
                "models": [],
            }

    async def summarize_journal(self, trades: list[dict[str, Any]], kpis: dict[str, Any]) -> dict[str, Any]:
        st = await self.status()
        if not st["available"]:
            return {
                "ok": False,
                "summary": (
                    "Ollama is not running locally. Trading and DuckDB analytics are unaffected. "
                    "Install Ollama and pull a small CPU-friendly model (e.g. qwen2.5:3b) to enable EOD summaries."
                ),
            }

        compact = [
            {
                "symbol": t.get("symbol"),
                "side": t.get("side"),
                "setup": t.get("setup"),
                "net_pnl": t.get("net_pnl"),
                "r_multiple": t.get("r_multiple"),
                "exit_reason": t.get("exit_reason"),
            }
            for t in trades[:25]
        ]
        prompt = (
            "You are a concise trading desk analyst reviewing a local Nifty 100 intraday paper/live session.\n"
            f"Session KPIs: {kpis}\n"
            f"Recent trades (JSON): {compact}\n"
            "Write 4 crisp bullet points: (1) performance takeaway, (2) best/worst setup, "
            "(3) risk discipline check, (4) one concrete adjustment for tomorrow. Keep it under 150 words."
        )
        payload = {
            "model": self.cfg.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
        }
        try:
            async with httpx.AsyncClient(timeout=self.cfg.timeout_sec) as client:
                r = await client.post(f"{self.cfg.base_url.rstrip('/')}/api/generate", json=payload)
                r.raise_for_status()
                body = r.json()
            return {"ok": True, "model": self.cfg.model, "summary": body.get("response", "").strip()}
        except Exception as e:
            return {"ok": False, "summary": f"Ollama request failed: {type(e).__name__}: {e}"}
