# Pre-registration v10: White's Reality Check over the strategies

**Date committed:** 2026-12-29

## Question
After searching over many strategies, is the best one better than equal-weight buy-and-hold?

## Statistic (White, 2000)
For each strategy, the daily return minus the benchmark's. V = max over strategies of
sqrt(n) times the mean excess return. Circular block bootstrap, block length 20,
2000 resamples, seed 0, resampled series centred at their sample means.
p-value = share of resampled maxima at or above V. Reject only if p < 0.05.

## Two families, tested separately
RC-1: the 18 z-score settings of preregistration_v1 (windows 10/20/30, entries
-0.5/-1.0/-1.5, exits 0.0/0.5), 5 stocks, development period 2020-2022, after costs.
RC-2: the Part 8 model (A), Part 10 arms B, C, D and the z-score rule (20, -1.0, 0.0),
38 stocks, the same 623 stitched days, after costs.
Benchmark in both: equal-weight buy-and-hold, no costs, same days.
The nets of Part 9 are excluded: re-running them costs about 15 minutes per net.

## This is a recomputation, not a new look
Every series comes from code and settings already fixed and spent. The script first
checks that RC-2's Arm A reproduces Sharpe 1.061 within 0.0005, and stops otherwise.
No ledger rows are added. The script writes ledger/reality_check_v10_output.txt once.

## Prediction recorded before any number
Cannot reject in either family (p >= 0.05).

## Known limits
- About 620 to 746 days: low power, so "cannot reject" says little.
- Buy-and-hold had a high mean over these days, so excess means are mostly negative.
- Arms B, C and D are variants of one model, so the strategies are strongly dependent.
- The grid was chosen after v1, so even RC-1 searches a space shaped by earlier knowledge.