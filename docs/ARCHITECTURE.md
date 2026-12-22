# Trading system design v2: AI/ML decision funnel (Intraday + Swing)

Status: design + validated prototypes (see Evidence). Nothing here is cleared for live money until a strategy passes
the promotion gate in `research/validation.py`.

## 1. What the evidence says (drives the design)
| Finding | Number | Design consequence |
|---|---|---|
| Simple daily rules (breakout, pullback, mean-reversion) after 0.40% round-trip cost | 0.03R best, DSR ~0.01, same as random placebo | Rules only generate CANDIDATES. They are not the edge. |
| Hand-written "senior trader" breakout screen | -0.12R (worse than taking every breakout, -0.11R) | Do not rely on eyeballed filters; learn quality from data. |
| ML false-breakout classifier (pre-trade) | OOS AUC 0.656 every year; false rate 26% accepted vs 47% rejected | Event-quality ML is the one layer with a real, stable signal. Keep it. |
| Filtering false breakouts alone | expectancy -0.11R -> -0.00R (cost ~0.1-0.15R/trade) | Avoiding false breakouts is necessary, not sufficient: need better stock selection and exit definition. |
| Cross-sectional ML ranker (top-10, weekly) | rank IC 0.012; excess vs universe +0.24%/5d (t=2.45); CAGR 10.7%, Sharpe 0.56, maxDD -27% vs NIFTY buy&hold 12.6% / -38% | Real but weak and partly market-regime timing (top features: VIX, breadth). Use as a SCREEN/prior, not a trade trigger. |
| Intraday ML (existing) | OOS AUC 0.50, 60 sessions only | Blocked by data. Needs Kotak historical 5m backfill (years) before any conclusion. |

Cost is the binding constraint: ~0.4% CNC / ~0.15% MIS per round trip. Every layer must be judged net of cost.

## 2. The funnel (same skeleton for both horizons; different data, features and horizon)
```
 S0 DATA + QUALITY      adjusted OHLCV, corp-action checks, point-in-time universe, global series (SPX, NIKKEI, HSI,
                        DXY, Brent, US10Y, USDINR, India VIX), FII/DII (live provider), results calendar
   |
 S1 MARKET DIRECTION    regime model -> P(up/down/chop) + risk scale.  "Always trade with the market":
   |                    LONG only in up-regime; SHORT (intraday only) only in down-regime; chop => stand aside or half size
 S2 STOCK SCREEN        swing   : cross-sectional LightGBM ranker (rank-normalised features, purged WF) -> top decile
   |                    intraday: pre-market "stocks in play" ranker (gap, overnight news, ATR expansion, sector/global cue)
 S3 SETUP CANDIDATES    rules only propose events: swing  = breakout of tested resistance / trend pullback
   |                                              intraday = ORB / VWAP reclaim / momentum
 S4 EVENT QUALITY       meta-label classifier P(win net of cost) + false-breakout classifier P(false); calibrated
   |                    (isotonic); conformal abstain when uncertain; cutoffs fitted on train data only
 S5 ENTRY DEFINITION    chosen BEFORE the order: breakout-confirm vs retest-limit; limit = level +/- k*ATR; max-chase
   |
 S6 EXIT DEFINITION     pre-committed bracket at entry (no discretionary management): stop = structure or MAE-q80 model,
   |                    target = MFE-q50/q75 model, time stop. Broker-side protective stop placed with the entry.
 S7 SIZING              fractional Kelly from calibrated p and payoff, capped by per-trade risk, portfolio heat, sector
   |
 S8 LIVE CONTEXT        news sentiment (FinBERT/LLM), earnings proximity, FII/DII, global cues => VETO / size multiplier only.
   |                    UNVALIDATED (no point-in-time history): runs in SHADOW first, logged, promoted only on live evidence
 S9 EXECUTION           idempotent order state machine (Kotak), MANUAL <-> AUTO toggle per tab
   |
 S10 LEARN + MONITOR    drift (PSI), live-vs-backtest slippage, champion/challenger retrain, auto-demote to PAPER,
                        bandit allocation across PROMOTED strategies (capped)
```

## 3. Technique selection (use the simplest tool that has shown signal)
| Job | Technique | Why / status |
|---|---|---|
| Regime / market direction | LightGBM classifier on index trend, breadth, VIX, SPX, DXY, crude (+ optional 3-state HMM as a feature) | Cheap, explainable; breadth/VIX already dominate the ranker. |
| Stock screening | LightGBM regression/LambdaRank on forward excess return, per-date rank-normalised features | Prototyped: IC 0.012, t=2.45 excess. Weak -> use as prior. |
| Event quality / false breakout | LightGBM binary + isotonic calibration + conformal abstain | Proven AUC 0.656. Triple-barrier labels, purged CV, embargo. |
| Entry style | Small classifier: breakout-confirm vs retest outcome, or rule chosen by regime | To build; label from realised net R by style. |
| Exit levels | LightGBM quantile regression: MAE q80 -> stop, MFE q50/q75 -> target (already coded for intraday in `engines/triple_barrier_ml.py`) | Pre-committed at entry. Trailing allowed only if separately validated. |
| Position size | Fractional Kelly on calibrated p; shrink by model uncertainty | Prevents ML noise from becoming size. |
| News / sentiment | FinBERT-class model or local LLM -> score + event tags (results, regulatory, M&A, fraud) | Live veto only; cannot be backtested. Never on the tick path. |
| Pattern similarity | `stumpy` matrix-profile / `chronos` forecasts as FEATURES, not signals | Already in repo; keep as optional features, test incremental AUC. |
| Strategy allocation | Thompson-sampling bandit with caps and a floor | Only over PROMOTED strategies; avoids chasing noise. |
| Not used | Deep nets / RL on 100 stocks x ~2.5k days; LLM price prediction | Overfit risk with this sample size; no evidence they add edge. |

## 4. Swing (CNC, 2-10 days, daily bars, ~10y history)
- S1 regime: NIFTY trend/breadth/VIX + overnight SPX; no new longs when regime is down.
- S2: ranker top decile, plus liquidity (>=INR 5 cr 20d turnover), results-in-next-3-days exclusion (live).
- S3: price-action candidates: close beyond a >=2x-tested resistance by >=0.25 ATR with strong close/volume, or pullback to rising EMA20.
- S4: false-breakout + P(win) classifiers decide; rules are inputs, not gates.
- S5/S6: breakout-confirm at next open (limit, max-chase) or retest limit at the level; stop below structure; target from MFE quantile; 10-day time stop; GTT/SL order at broker.
- Gap risk: overnight sizing uses worst-gap quantile of the stock, not just ATR.

## 5. Intraday (MIS, 5m bars)
- S0 blocker: only 60 sessions in yfinance. Plan: Kotak `historical_data` backfill + nightly recording of own 5m bars to build years of history; models stay PAPER until then.
- S1: NIFTY 5m trend vs VWAP + opening drive + SPX/Asia overnight cue; trade WITH index direction only.
- S2: 08:30 stocks-in-play ranker (gap %, overnight news score, prior-day range expansion, sector strength, RVOL pre-open).
- S3: ORB / VWAP reclaim / momentum events.
- S4: false-breakout classifier on 5m features (breakout margin/ATR, bar strength, RVOL, time of day, ORB width, index alignment, spread proxy); only high-quality events pass.
- S5/S6: limit entry inside max-chase; MAE/MFE quantile bracket; hard flat 15:00; daily loss lock.

## 6. Validation gate (unchanged, applies to every layer)
Purged + embargoed walk-forward, net of CNC/MIS cost, deflated Sharpe >=0.90 with the true trial count, PBO <=0.5, >=60%
positive folds, bootstrap 5th-percentile trade return >0, survives +50% costs, placebo must fail. A model that only
improves AUC but not net expectancy does not ship.

## 7. Build order
1. Regime model (S1) + wire real SPX/VIX gate. 2. Combine ranker (S2) + false-breakout (S4) + quantile exits (S6) into one
swing pipeline and run it through the gate. 3. Kotak intraday history backfill, then repeat for intraday. 4. Live context
layer in shadow mode. 5. Execution state machine, Intraday/Swing tabs, AUTO toggle, auth, monitoring.
Known data caveats: current-constituent universe (survivorship bias), yfinance adjusted data quality, costs assumed.
