# Runbook

## Start / stop
- `run_cockpit.bat` (binds 127.0.0.1:8000 only). Open http://127.0.0.1:8000 .
- The page embeds a per-install API token (`data/api_token.txt`, or env `COCKPIT_API_TOKEN`). Every POST/PUT and the WebSocket need it;
  foreign Host/Origin headers are refused. Never expose the port beyond loopback.

## Daily routine (manual SYNC replaces any scheduler)
1. After the market close (~16:00 IST) click **SYNC** (Intraday or Swing tab, same button).
   Steps: `data` (incremental prices + global series) -> `retrain` (optional) -> `suggestions` -> `positions` (paper fills, live order sync,
   reconciliation) -> `auto` (only if AUTO is legitimately enabled) -> `intraday` (optional backfill + retrain).
2. Weekly: tick **full data refresh** (re-downloads 10y so dividend/split adjustment stays consistent) and **retrain model**.
   A retrained challenger replaces the champion only if OOS AUC >= 0.58, false-rate separation >= 10 pts and AUC no worse than champion - 0.01.
3. Before the next open: review Swing cards, paper-enter or (when allowed) live-enter. Live swing entries are AMO limits; **a DAY stop order
   expires nightly, so SYNC every trading day while any LIVE swing position is open** (SYNC re-places missing stops; if you skip it the
   position is unprotected and an alert fires on the next sync).

## Safety states (what each banner means)
| Signal | Meaning | Action |
|---|---|---|
| Model health DEGRADED | live false-breakout ranking no better than chance (>=30 resolved breakouts) | LIVE blocked, AUTO disengages; paper only; retrain / investigate |
| Model health STALE | price data >5 days old | run SYNC |
| LIVE FROZEN | reconcile found broker holdings != book | compare with Kotak, fix, SYNC again |
| Validation UNVALIDATED | no strategy passed the promotion gate | paper trade only; AUTO and LIVE swing are blocked |
| PANIC: STOP AUTO | both tabs -> MANUAL, pending entries cancelled | open positions stay; exit them explicitly |

## Alerts
Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` for push alerts (stop failures, unprotected positions, reconcile mismatch, sync failures,
engine CRITICAL events). Without them events still go to `logs/app.jsonl` (JSON lines, rotated 5 MB x 5).
`/api/metrics` exposes Prometheus-style gauges.

## First live swing trade checklist (never skipped)
CNC/AMO order fields and the holdings reconciler are written to Kotak's documented contract but have NOT been exercised against the live
broker. Do this smoke test BEFORE any live use (it checks the broker plumbing, not profitability), in MANUAL mode, 1 share of a liquid stock:
1. Market open, Kotak connected, feed KOTAK and fresh, live orders armed deliberately.
2. CNC limit entry -> confirm fill in the Kotak order book and in the local ledger (qty, price).
3. Protective stop placed at the broker -> confirm it appears as an open SL order.
4. Place an AMO entry after hours -> confirm it is accepted, then cancel it and confirm the cancel.
5. Exit manually -> confirm the SL order is cancelled and positions/holdings reconcile with `/api/swing/positions`.
6. Record planned vs actual fill price (slippage) and charges vs the cost model.
Stop and disarm if any step is unclear. Rule: promotion needs the forward scoreboard (`/api/scoreboard`) bar, not just this test.

## Known limitations
- No swing strategy is promoted yet, so LIVE swing and AUTO are intentionally unavailable.
- Intraday AUTO is not implemented; intraday entries remain one-click.
- Intraday ML lacks history (yfinance 5m limit); Kotak historical backfill is the fix.
- News/sentiment/fundamentals are live-only and unvalidated; they can veto (results within 3 days, severe headlines) but never add conviction.
- FII/DII flows are not wired in (no reliable programmatic source selected).
- Legacy engine, `cockpit.duckdb` and the old training pipeline were removed; `data/market_data.duckdb` is the single intraday store. A final copy of the old file is at `data/backups/legacy_cockpit_duckdb_final.duckdb`.

## Choosing the swing broker (Kotak Neo or Upstox, official APIs only)
`GET /api/broker` shows both. `POST /api/broker/select {"name":"upstox"|"kotak"}` switches the swing path (refused while LIVE swing
positions/orders exist; never arms anything). Intraday data/orders still run through Kotak.
**Upstox setup:** create an app in the Upstox developer console, set redirect URI `http://127.0.0.1:8000/api/upstox/callback`, put
`UPSTOX_API_KEY` / `UPSTOX_API_SECRET` in `.env` yourself, and register this machine's static IP in the console (order APIs are
rejected from other IPs: UDAPI1154; Upstox says IPs change at most once a week and a change invalidates tokens).
Daily login: open `GET /api/upstox/login_url`, visit the URL, log in at Upstox, you are redirected back to the callback; the token
expires ~03:30 next day. Then arm with `POST /api/upstox/arm {"confirm_phrase":"ENABLE_LIVE_ORDERS"}`. Orders are never auto-retried.
The Upstox adapter has been tested only against a fake HTTP session (contract tests), NOT against the real service: run the 1-share
smoke test (above) before any real use. Upstox v2 order APIs are marked deprecated in favour of v3 (cancel/modify v3 pages were not
read; this adapter uses v3 place and v2 cancel/details/holdings).

## Local analyst (Ollama)
Ollama runs locally (installed per-user; model `qwen2.5:3b`, ~1.9 GB, CPU). "Ask analyst" on a swing card calls `/api/analyst/{symbol}`:
the verdict (SKIP / WATCH / PAPER_ONLY / ELIGIBLE) is decided by code; the model only words the explanation and its output is rejected
(template used) if it states a number that is not in the tool facts or promises an outcome. First call after idle takes ~40-60 s.
`?llm=false` returns the template instantly. If Ollama is stopped the analyst still works in template mode. It cannot place orders.
