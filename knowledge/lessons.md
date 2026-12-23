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

## Market-regime lesson
The only robust ideas found: (1) trade less when the benchmark trend is down, (2) size by risk (ATR stop distance), (3) keep costs low (fewer round trips). These improve risk, not expected return.

## Process lessons
- Pre-register parameters and test on a hold-out; report all variants tried (multiple-testing penalty).
- Compare against equal-weight basket and random-entry placebo, not just the index.
- A language model cannot be back-tested cleanly (training data contamination). Judge it only on forward paper results versus random and equal-weight baselines, at least 100 resolved suggestions.
- Retail evidence: SEBI studies of equity derivatives found about 91-93% of individual traders lose money. Base rate for discretionary trading is poor.
