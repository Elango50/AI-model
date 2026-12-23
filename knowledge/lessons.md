# Lessons from this project's own research (evidence, 2026-12)

## Swing tournament: no rule passed the promotion gate
10-year walk-forward, 96 symbols, 0.40% round-trip CNC cost. Gate: >=150 trades, expectancy >=0.1R, PF >=1.2, DSR >=0.9, >=60% positive folds, PBO <=0.5, maxDD <=25%, bootstrap p5>0, survives +50% costs. All 20 strategies were REJECTED.
Best: MA stack confluence +0.133R PF 1.32 (fails DSR 0.68, folds 57%). Book trend +0.057R. Frog-in-the-pan +0.073R. Trend template +0.070R. ROC breakout +0.059R. VCP -0.208R. Qullamaggie -0.164R. Placebo random entry +0.002R.
Takeaway: textbook setups on large liquid Indian stocks are roughly cost-neutral, not edges. Treat any rule as a hypothesis, not a signal.

## MA stack pre-registered hold-out
Parameters chosen on pre-2023 data, tested on 2023+: +0.078R, PF 1.17; +50% costs gives +0.033R. By year 2023 +0.445R, 2024 -0.097R, 2025 -0.068R, 2026 -0.249R. Random-entry placebo p95 +0.076R, so it is indistinguishable from luck. Edge decays out of sample.

## Survivorship bias is large
Momentum on today's Nifty 100 members: 27% CAGR. Same rule on point-in-time membership: 4.6% CAGR, Sharpe 0.31, drawdown -43%. Random 10 of PIT members: 6.4%. Equal-weight PIT members: 12.2%, Sharpe 0.76, beating Nifty 10.5%. Any test using today's constituents overstates results. Delisted losers are missing from the data, so true results are likely lower.

## Dual momentum
Absolute-momentum cash rule (cash if Nifty 12m return <= 6%) hurt: 11.7% vs 25.5% ranking-only (survivor-biased), because it missed the 2020 rebound. Ranking beat Nifty but not equal-weight on risk-adjusted terms.

## Intraday ML
Full-year 5-minute data, 246 sessions, 14,222 setups: out-of-sample AUC 0.50, filtered expectancy negative, all promotion checks failed. 70% of trades end at the forced flat, under 3% reach target. A stop/target grid on the full year was negative for every variant (about -0.075R). An earlier +0.066R result on 62 sessions was a small-sample artifact. Lesson: short samples manufacture edges; always re-test on the longest data available.

## Market-regime lesson (HYPOTHESES, not yet tested on point-in-time data)
Candidate risk ideas: (1) hold less when the benchmark trend is down, (2) size by risk (ATR stop distance), (3) keep costs low (fewer round trips). These might reduce drawdown; none has been shown to raise expected return, and the market filter has not been tested on the survivorship-corrected basket. The dual-momentum test used a 12-month cash rule and it hurt.

## Process lessons
- Pre-register parameters and test on a hold-out; report all variants tried (multiple-testing penalty).
- Compare against equal-weight basket and random-entry placebo, not just the index.
- A language model cannot be back-tested cleanly (training data contamination). Judge it only on forward paper results versus random and equal-weight baselines, at least 100 resolved suggestions.
- Retail evidence: SEBI studies of equity derivatives found about 91-93% of individual traders lose money. Base rate for discretionary trading is poor.

## Analog engine (kNN of similar past situations), point-in-time Nifty 100, 2019-2026
12 volatility-normalised features (returns 5-120d, distance from 50/200 DMA, 52w-high proximity, drawdown, vol ratio, relative strength, market trend). Quarterly walk-forward refit, 10-day forward outcome, 0.4% cost, 223k stock-days.
Rank IC of predicted mean return vs realised: 0.010 (t 1.4, overstated by overlap); simple relative-strength IC 0.001. Top-decile picks earned 0.37% per 10 days vs 0.32% for all members and 0.38% for random picks; in the 2023+ hold-out 0.16% vs 0.18% for all members. Predicted win-probability was flat against realised (bins 0.38-0.59 predicted, 0.50-0.53 realised): no calibration.
Dynamic stop/target from the analogs' adverse/favourable excursion quantiles (stop = MAE q20, target = MFE q50) was worse than just holding 10 days: -0.30% hold-out vs +0.16%. Fixed -5%/+8% and -3%/+6% stops/targets were also worse than holding. Stops and targets cost money on noisy daily closes; they only cap risk.
Lesson: similarity in price-derived features does not carry information about the next 10 days for large Indian stocks. Use the engine to describe the spread of past outcomes (how wide is risk), never as a forecast of direction.
