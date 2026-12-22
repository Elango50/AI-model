# Nifty 100 Intraday Trading Cockpit

Local research and execution prototype built with **FastAPI**, **DuckDB**, **NumPy/pandas**, and **kotakneoapi v3.0.13**. The active server starts with **MOCK quotes**; connecting Kotak switches the feed to **KOTAK**. This is not a production-readiness or profitability claim. Live execution is broker-connected and explicitly armed; model outputs remain research-only unless their promotion checks pass.

The active stock universe is the 100 constituents in [`config/nifty100.yaml`](config/nifty100.yaml), based on the official Nifty Indices CSV reviewed on 2026-12-20. Refresh this snapshot after index rebalances. The NIFTY 50 index remains the market-regime benchmark. MOCK `base_price` values are simulator seeds, not live quotes. Models now record their training universe; artifacts from another or unrecorded universe are not loaded by the active cockpit. Backfill current constituents and retrain before interpreting scores.

## What's new: research, Swing tab, Sync
- **Intraday / Swing tabs** in the cockpit; **SYNC** button runs data refresh -> retrain -> suggestions -> position sync (see `docs/RUNBOOK.md`).
- **Design and evidence:** `docs/ARCHITECTURE.md`. Research harness: `python -m research.tournament`, `python -m research.false_breakout`.
- **Swing** is suggestion + paper/live-CNC book. No swing strategy has passed the out-of-sample gate, so LIVE swing and AUTO are blocked by design.
- API writes require the per-install token (`app/security.py`).

## Quick Start

```powershell
# 1. Run preflight checklist + automated test suite
.\.venv\Scripts\python.exe run_preflight.py --tests --check-ip

# 2. Launch cockpit (binds strictly to 127.0.0.1:8000)
.\run_cockpit.bat
```

Open **http://127.0.0.1:8000**.

## Active Architecture

`app/main.py` starts `CoPilotEngine(feed_mode="MOCK")`. MOCK prices are simulator output, not quotes. Connect Kotak in the cockpit to switch to broker ticks; confirm the displayed `feed_mode` and `candle_source` before acting. The `core/engine.py`, `core/broker.py`, and `config/settings.yaml` paths below are legacy and are not the active execution path.

| Phase | Capability | Key Modules |
| --- | --- | --- |
| **Selection** | Rule-based candidate generation with ranker/MetaFilter/Triple-Barrier advisory scoring | `core/screener_engine.py`, `engines/` |
| **Execution** | PAPER simulation; gated Kotak MIS limit entries, protective SL orders, and broker-managed exits | `core/screener_engine.py`, `feeds/broker_bridge.py`, `app/main.py` |
| **Data** | MOCK demo feed or Kotak ticks and historical bars; local DuckDB persistence | `feeds/`, `data/` |
| **State** | SQLite position/trade ledger, daily risk lock, cooldown, and operator cockpit | `core/state_ledger.py`, `app/static/` |
| **Config** | `config/settings.yaml` holds server/logging/Kotak settings; `config/trading_config.yaml` holds all trading rules | `core/config.py` |

## Safety & Production Guardrails

- **Online IST Market Clock:** live actions require a verified clock; MOCK mode has a fixed demo-time fallback.
- **Starts in MOCK/PAPER.** Switching to live execution requires a connected Kotak session, a fresh feed, market open, an approved current trade card, and typing `ENABLE_LIVE_ORDERS`.
- **Active Session Controls:** entry window is `09:25–14:15 IST`; hard-flat target is `15:00 IST`, ahead of Kotak's configured MIS square-off. Broker-managed positions are retained locally if exits or stop cancellation cannot be confirmed.
- **Single-Instance Lock:** `data/cockpit.lock` prevents two processes from double-ordering (stale PIDs auto-cleared on startup).
- **Crash Recovery:** `data/engine_state.json` is atomically saved on every trade/kill/reset/preset change and restored on restart for the same IST trading date.
- **User-selected capital:** Adjust starting capital from the cockpit header. The setting persists locally in `data/capital_settings.json`; max notional recalculates at 2× capital while the existing ₹1,000 net risk cap per trade remains fixed. Capital cannot be changed while a position is open.
- **Model readiness:** artifacts must match the active NIFTY 100 universe and exact runtime feature contract. Existing validation reports have not established a live edge; retrain and independently validate before enabling model-gated entries.
- **ML Meta-Filter (`SHADOW` default):** pure NumPy + JSON. No LLM on the live tick path; optional Ollama checklist veto only.

## Morning Checklist (Live Trading)

1. Start in MOCK and verify the UI labels the feed as MOCK; simulated prices are not market data.
2. Connect Kotak and verify the UI reports KOTAK with fresh ticks before considering a live order.
3. Check risk limits, position state, current approved card, and broker positions. Do not rely on the saved model reports as evidence of profitability.
4. Arm live orders only when market, account, and operator safeguards are satisfied. Entry, exit, stop modification, and cancellation routes can place real orders.
5. Reconcile any uncertain/critical broker state directly with Kotak before resuming or disconnecting.

## Configuration (`.env`)

Copy `.env.example` to `.env` (never commit `.env`):
`KOTAK_CONSUMER_KEY`, `KOTAK_MOBILE`, `KOTAK_UCC`, `KOTAK_MPIN`, `KOTAK_ENV` (default `prod`), optional `KOTAK_TOTP_SECRET`, optional `OLLAMA_BASE_URL` / `OLLAMA_MODEL`.
