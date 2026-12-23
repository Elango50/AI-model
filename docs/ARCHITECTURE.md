# Trading system design v3: evidence-first decision support (Intraday + Swing)

Status: v3 supersedes v2 (the 10-stage "find the edge" funnel). Everything below follows from measured results.
Nothing is cleared for live money until a strategy passes the promotion gate AND the forward scoreboard.

## 1. What the evidence says (all net of cost; details in `knowledge/lessons.md` and `models/*.json`)
| Finding | Number | Consequence |
|---|---|---|
| 20 swing strategies, 10y walk-forward, 0.40% round trip | all REJECTED; best +0.13R, fails DSR/folds | Rules are hypotheses, never signals. |
| Survivorship | momentum 27% CAGR on today's members -> 4.6% on point-in-time members | Any result on current constituents is inflated. Use `research/pit.py`. |
| Earlier "false-breakout AUC 0.656" and "ranker IC 0.012" | measured on survivor universe | Treat as UNCONFIRMED until re-run on PIT data. |
| Intraday ML, full year (246 sessions, 14k setups) | AUC 0.50; every stop/target variant negative | Intraday stays RESEARCH_ONLY / MANUAL. |
| Analog engine (kNN similar situations), PIT, 2019-26 | rank IC 0.010; top decile = all members; no calibration | Similarity does not forecast direction. |
| Stops/targets from past excursions (S6 in v2) | worse than holding 10 days (hold-out -0.30% vs +0.16%) | Exits only cap risk; they are not alpha. S6 is demoted to "risk cap". |
| Market trend filter / vol targeting on equal-weight PIT basket | Sharpe 0.81 -> 0.48 / 0.68; timing = random (placebo 0.46) | No filter adds risk-adjusted return. Optional comfort setting only. |
| Equal-weight PIT basket, always invested (incl. delisted names from NSE bhavcopy) | 12.75% CAGR, Sharpe 0.79, DD -41% (merger consideration not modelled) | Best tested baseline. Everything must beat it. |
| FII index-futures positioning (NSE participant OI, 2016-26) | best t = 1.2 over 4 variants | No predictive value found; keep out of decisions. |
| SEBI studies | ~91-93% of retail derivatives traders lose | Base rate for discretionary trading is poor. |

## 2. Product definition (what this system is)
A decision-support and discipline tool, not a signal generator:
1. **Baseline:** the broad equal-weight basket is the default answer and the benchmark for every idea.
2. **Ideas** (swing breakout/pullback candidates) are shown as *hypotheses* with base rates, costs and the evidence status; the
   suggestion engine may only graduate on the forward scoreboard (section 4).
3. **Risk layer** that does work regardless of edge: position sizing from stop distance, liquidity cap, portfolio heat, sector and
   drawdown locks, cost/tax gate, data-quality gate, corporate-action/news veto, audit trail, kill switch.
4. **Local analyst (optional, advisory):** retrieves cited knowledge (`knowledge/`), reads analog outcome *spreads* for risk
   context, explains the card. Contract in section 5.

## 3. Validation (unchanged gate + two fixes)
Purged walk-forward, net of cost, DSR >= 0.90, PBO <= 0.5, >= 60% positive folds, bootstrap p5 > 0, survives +50% costs, placebo must fail.
Fixes in v3: (a) `n_trials` is now **cumulative across the project** (`research/trials.py`, `models/trial_ledger.json`) so
later studies are penalised for everything tried before; (b) new work must use point-in-time membership (`research/pit.py`).
The tournament itself still runs on current constituents (needs OHLC for delisted names, which Yahoo does not serve) and says so in its caveats.

## 4. Forward evidence loop (the only route to live)
Every suggestion, taken or not, is logged and resolved (`ops/outcomes.py`, `suggestion_log`). `ops/scoreboard.py` (`/api/scoreboard`)
scores resolved triggered suggestions against equal-weight universe and random same-size picks over the same dates.
**Frozen bar:** >= 100 resolved, paired t >= 2 vs equal-weight, mean above random p95. Until then status is COLLECTING/NOT_BETTER and
live swing + AUTO remain blocked by `execution/modes.py`.

## 5. Local analyst contract (BUILT: `analyst/`, `GET /api/analyst/{symbol}`, "Ask analyst" button on swing cards)
- Output is JSON validated by code: every price/number must come from a tool result (indicators, analog spreads, cost gate, risk gate); free text cannot introduce prices.
- Must state: base rate (equal-weight, random), evidence status of the idea, costs, worst-case loss, and abstain by default.
- Cannot place, modify or cancel orders; cannot change limits or modes. Cannot be back-tested (training-data contamination), so it is judged only by the forward scoreboard.
- Retrieval is keyword (BM25); no claim from a retrieved source is treated as evidence of edge.

## 6. Intraday
Data blocker resolved (365 days of Kotak 5m in `data/market_data.duckdb`); result negative. Stay MANUAL, paper only, hard flat 15:00, daily loss lock.

## 7. Open items (owner / environment dependent)
Kotak CNC/AMO + protective-stop smoke test with 1 share (checklist in `docs/RUNBOOK.md`); static-IP and SEBI retail-algo rule check for the broker;
cash-market FII/DII flows (JS-rendered, no static file); results-quality data. Owner decisions: smoke test after the base app is done; secrets stay in `.env`; no CI/CD (workflow removed).
Data crawls (static public files, no API): `feeds/nse_bhavcopy.py` (point-in-time prices incl. delisted names), `feeds/nse_participants.py` (FII/DII/Pro/Client F&O positions).

## 8. Implementation status (2026-12-23)
| Piece | Where | Status |
|---|---|---|
| Baseline (equal-weight / index fund) | `signals/baseline.py`, `/api/baseline`, Overview panel | built; informational only |
| Forward scoreboard | `ops/scoreboard.py`, `/api/scoreboard`, Overview panel | built; COLLECTING until 100 resolved ideas |
| Analyst tools (base rates, own-history risk, analog spread, cited knowledge) | `analyst/tools.py` | built |
| Analyst verdict (code-decided, never above PAPER_ONLY without promotion + scoreboard) | `analyst/agent.py` | built, tested |
| Local LLM wording (Ollama `qwen2.5:3b`, CPU, ~40 s per answer) with number/promise validator and template fallback | `analyst/agent.py` | built; model installed |
| Knowledge base (BM25, 1,786 chunks) | `knowledge/` | built |
| Risk layer, cost/tax gate, audit, kill switch | `execution/`, `core/`, `ops/` | existing |
| Brokers: Kotak Neo + Upstox (official APIs), selectable | `execution/brokers.py`, `execution/upstox_broker.py` | built; Upstox only contract-tested |
| Live trading / AUTO | `execution/modes.py` | blocked until promotion + scoreboard bar |
