# Algo-trader gap review (swing + platform)

Reviewer stance: "would I put money behind this?" Findings, what was fixed, and what remains.

## Fixed in this pass
| # | Gap | Why it matters | Fix |
|---|---|---|---|
| 1 | **No portfolio-level risk.** Each card was sized alone (0.5% risk), so six cards = 3% at risk, possibly all in one sector. | Correlated losses are how small accounts die. | `execution/portfolio_risk.py`: max positions (6), max per sector (2), portfolio heat (3% of capital), capital deployed (80%), **drawdown lock** (no new entries at 5% below the book's peak). Enforced server-side on every PAPER and LIVE entry (`/api/swing/enter`), and shown on each card (buttons disabled with the reason). Limits live in `config/trading_config.yaml: swing_risk`. |
| 2 | **No liquidity cap.** Only a boolean "liquid" turnover flag. | Size vs volume decides slippage. | Quantity is capped at 1% of 20-day average volume; the card says when the cap applied. |
| 3 | **No data-quality gate.** Bad bars silently become bad signals. | Real example found immediately: VEDL shows a -65% day (demerger not price-adjusted) and TRENT a +33% day; 3 new/restructured listings have <300 bars. | `research/dq.py` runs on every Sync (stale bars, corrupt/non-positive prices, unadjusted split jumps, zero volume, calendar gaps). Failing symbols are excluded from ideas and listed in Operations. |
| 4 | **No audit trail.** | You must be able to reconstruct who did what. | `audit_log` table; sync start, entries (also blocked ones), exits, mode changes, panic stop, arm/disarm are recorded; `/api/audit`; shown in Portfolio. |
| 5 | **No performance analytics.** | Paper evidence is the only route to unlocking live. | `/api/performance`: equity curve, drawdown, win rate, profit factor, expectancy in R, by-exit-reason; UI warns until 30+ trades. |
| 6 | **No backups.** | Book + suggestion log are the evidence base. | Online SQLite snapshot after every Sync (`data/backups`, last 14 kept). |
| 7 | **UI hid the real state.** | Operators need gates, evidence and limits in one place. | New platform shell: Overview (readiness gates, ideas, next steps), Intraday, Swing, Portfolio (limits, equity curve, positions, history, audit), Research (tournament, model evidence, limitations), Operations (limits, data quality, sync history, backups). |

## Open gaps (not fixable by code alone) - ranked
1. **No proven edge.** Every swing strategy is REJECTED after 0.40% round-trip cost; the false-breakout filter only gets to break-even. Live and Auto stay locked by design. The evidence has to come from forward paper trading (30+ resolved) and from better alpha research, not from more tuning.
2. **Survivorship bias.** Backtests use today's Nifty-100 constituents; real results will be worse. Needs a point-in-time constituents file.
3. **Intraday has no validated model** (OOS AUC about 0.5 on ~60 sessions). Needs years of 5-minute history (Kotak historical backfill).
4. **Kotak CNC/AMO order and holdings calls are untested** against the real broker (1-share smoke test required before any live use).
5. **Cost realism for small capital.** At INR 1 lakh, fixed charges make marginal trades cost-negative (cards flag net R:R < 1.4). More capital per trade or fewer, larger positions improves net edge.
6. **No live slippage tracking** (planned vs actual fill) until live fills exist.
7. **FII/DII and results-quality data** are not wired (context layer is shadow only).
8. Legacy engine and `cockpit.duckdb` removed (done); GitHub CI never executed.

## Update 2026-12-23 (design review pass)
| Gap | Status |
|---|---|
| Design doc stale (v2 funnel, survivor-biased numbers) | Rewritten as v3 (`docs/ARCHITECTURE.md`). |
| Trial count too low for deflated Sharpe | Fixed: cumulative `research/trials.py`; tournament uses it. |
| Survivorship only quantified in a script | `research/pit.py` shared loader; v3 states survivor-universe results are unconfirmed; tournament caveat updated. Delisted-name prices now crawled from NSE bhavcopy (`feeds/nse_bhavcopy.py`, 9 of 10 missing names; corporate-action jumps neutralised and logged). |
| Exit design (S6) unsupported | Tested (analog + fixed grids): worse than holding. Demoted to risk cap. |
| No forward scoreboard vs baselines | Added `ops/scoreboard.py` + `/api/scoreboard` with frozen success bar. Suggestion logging already existed. UI panel not wired yet. |
| Market-filter hypothesis untested | Tested on PIT basket: no risk-adjusted benefit; timing equals placebo. |
| Tax in paper P&L | Already present (`research/tax.py`, `/api/performance`). |
| CI | Removed by owner decision (no CI/CD). |
| Broker CNC/AMO + overnight stop untested | Deferred until the base app is done (checklist in RUNBOOK). |
| Secrets in plaintext `.env`; no keyring | Owner decision: keep as is. |
| Local LLM analyst unvalidated | Contract defined (v3 section 5); not built. |
| FII/DII data | Static NSE participant-OI CSVs crawled (2016-26) and tested: no predictive value. Cash FII/DII not obtainable without a JS browser or API. |
