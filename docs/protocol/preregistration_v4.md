# Pre-registration v4: walk-forward fitting, purged CV and PBO

**Date committed:** 2026-12-17
**Data hash (v1, 5 stocks):** 4f26e373f70ebbf78a99d1ad18789697293093cf1e4158bbb1fee176f41c0e7a

## Question
If I pick the best z-score setting using only past data, does the pick
still work on the next unseen block? And how likely is it that the best
setting on the whole development period is just luck (PBO)?

## Data used
Development period only: 2020-01-01 to 2022-12-31 (about 750 days).
The period 2023-01-01 to 2025-12-30 is NOT touched in Part 7. It stays
unspent for a later single look. Caveat: it is already contaminated for
the (20, -1.0, 0.0) setting, because v1 was run on the full period.

## Grid (fixed, 18 settings)
- window: 10, 20, 30
- entry: -0.5, -1.0, -1.5
- exit: 0.0, 0.5
Order for tie-breaks: window, then entry, then exit, all ascending.
Nothing is added to or removed from the grid after this commit.

## Selection metric
Portfolio Sharpe after Indian delivery costs (default 12 bps buy, 10 bps
sell), equal-weight, 5 stocks. Zero trades means Sharpe 0.
Ties go to the earlier setting in the grid order above.

## Walk-forward with fitting (expanding window)
- Cut the development days into 6 equal blocks by row count.
- Fold i (i = 1..5): train on blocks 1..i, test on block i+1.
- On each fold, pick the setting with the best training Sharpe, then apply
  it to the test block only.
- Signals are computed on the full price history up to the end of the test
  block (causal), then cut, so the test block has no warm-up gap.
- Embargo: the last 30 trading days of each training span are ignored when
  scoring the training Sharpe (30 = the longest window in the grid).
- Stitch the 5 test blocks into one return series.

## Purged k-fold with embargo
Same 6 blocks. Each block is tested once with the other 5 as training.
Training days within 30 trading days before or after the test block are
dropped (purge and embargo). Used to check the picks are stable.

## PBO (probability of backtest overfitting)
CSCV method (Bailey, Borwein, Lopez de Prado, Zhu 2014): 8 equal blocks,
all 70 ways to choose 4 as in-sample. Metric: net Sharpe. PBO = share of
splits where the best in-sample setting ranks below the median out-of-sample.

## Benchmark
Equal-weight buy-and-hold, no costs, over exactly the same stitched test days.

## Pass/fail rule (written before any number)
PASS only if ALL three hold:
1. Stitched walk-forward Sharpe after costs is above the benchmark Sharpe.
2. The 95% block-bootstrap interval of that Sharpe has a lower end above 0.
3. PBO is below 0.5.
Otherwise the verdict is NO EDGE. No new settings, folds or metrics are
tried after seeing the result.

## Trial count
All 18 settings run on the development period are added to
ledger/trials.csv (one row each, empty fields not "n/a", no commas in notes).
The trial count then rises from 4 to about 22. The Deflated Sharpe will
drop for that reason, and that is intended.

## Known limits (stated in advance)
- About 625 stitched test days: the Sharpe standard error is roughly 0.6,
  so this test can only fail to reject, not prove an edge.
- Training starts at about 125 days, so early picks are noisy.
- The strategy is long-only and lost to buy-and-hold in v1. A fit can pick
  the setting that suits the 2020 crash.
- 5 stocks chosen today: survivorship bias.

## Decisions fixed before the run
- The risk overlay (target vol 10%, 20-day window, 15% drawdown stop, 20-day
  cooldown, cap 1.0) is reported as a DESCRIPTIVE line only. It does not
  affect the verdict. It ignores the cost of resizing, which flatters it.
- The run script appends the ledger rows itself: 18 grid rows plus 1 overlay
  row, so the trial count goes from 4 to 23. This replaces "about 22" above and
  is a change from "add rows by hand" in ADR 0004.
- sharpe_before_costs is left empty in the 19 new rows.
- The script refuses to run if its output file exists. It runs once.
- No setting, fold, metric or threshold changes after seeing the output.