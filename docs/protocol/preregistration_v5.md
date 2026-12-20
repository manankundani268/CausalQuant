# Pre-registration v5: leak-safe ML on the 38-stock universe

**Date committed:** 2026-12-19
**Data hash (v2, 38 stocks):** d7ce6c35a2182e8d99c7343f78282a3c2c09e7d3567fc85b673dcc0e684c7b9b

## Question
Does a boosting model, fed only past information, find long entries that
beat equal-weight buy-and-hold after Indian delivery costs, on blocks it
has never seen?

## Data used
Development period only: 2020-01-01 to 2022-12-31. All 38 stocks pooled.
2023-01-01 to 2025-12-30 is NOT touched in Part 8. It is already
contaminated (z-score in v1, forced pair in Part 6).

## Features (5, all from the past, same for every stock)
ret1, ret5, ret20 (past returns over 1, 5, 20 days), vol20 (std of the
last 20 daily returns), z20 (20-day rolling z-score of price).
No ticker identity, no calendar features. Each feature must pass a
cut-the-future causality test.

## Label (triple barrier, fixed)
On day t, upper barrier = close * (1 + 1.5 * vol20), lower barrier =
close * (1 - 1.5 * vol20). Walk forward up to 10 trading days.
Label = 1 if the upper barrier is hit first, otherwise 0 (lower first or
time out). Each label stores its end date t1. A label must never use
prices before t or after t1.

## Model (fixed, no tuning)
scikit-learn GradientBoostingClassifier: n_estimators=100, max_depth=3,
learning_rate=0.05, random_state=0. These values are not changed.

## Trading rule
Predicted probability p on day t. Long that stock from the close of day t
if p > (base rate of label 1 in the training data) + 0.05, otherwise flat.
The engine shifts positions by one day. Equal weight across the 38 stocks,
costs 12 bps buy and 10 bps sell.

## Splits (purged, expanding)
Same 6 date blocks as v4 (by row count of the dev dates). Fold i trains on
blocks 1..i and tests on block i+1 (5 folds). A training sample is dropped
if its t1 is on or after the first test date, or within 10 trading days
before it (embargo). The 5 test blocks are stitched.

## Arms
- Arm A (primary): the model alone decides which stocks to hold.
- Arm B (descriptive only): meta-labeling. Only days where the z-score
  rule (window 20, entry -1.0, exit 0.0) would enter are candidates, the
  model says take or skip, and the label is the same triple-barrier label.
  Arm B does not affect the verdict.

## Benchmarks
1. Equal-weight buy-and-hold, no costs, on exactly the stitched test days.
2. The z-score rule (20, -1.0, 0.0) on the same days (descriptive only).

## Shuffled-label test
Repeat the full walk-forward 50 times with the training labels shuffled
(seed 0). Real Sharpe must be at or above the 95th percentile of these 50.

## Pass/fail rule (Arm A only, written before any number)
PASS only if ALL hold:
1. Stitched Sharpe after costs is above the buy-and-hold Sharpe.
2. The 95% block-bootstrap interval has a lower end above 0.
3. Real Sharpe is at or above the 95th percentile of the shuffled-label runs.
Otherwise NO EDGE. Nothing changes after seeing the result.

## Trial count
Arm A and Arm B each add one row to ledger/trials.csv. The shuffled-label
runs add no rows. The ledger goes from 23 to 25. The script writes the rows
itself, refuses to run if its output file exists, and runs once.

## Known limits (stated in advance)
- 38 stocks move together, so the effective sample is far smaller than
  the row count (about 28,000).
- About 620 stitched test days: Sharpe standard error near 0.6, so this
  test can fail to reject but cannot prove an edge.
- Barrier labels overlap in time; the purge handles training leakage but
  not the overlap among test labels.
- Survivorship bias: the 38 stocks are today's large companies.
- The fixed model and the 1.5 x vol barrier are my choices, made after
  seeing v1 to v4, so they carry earlier knowledge.
- The v2 parquet is gitignored, so others cannot verify the hash.


## Decisions fixed before the run
- Features and labels are built from prices up to 2022-12-31 only. The last 10
  dev days have no label.
- Arm B candidates: days when the z-score rule (20, -1.0, 0.0) is holding a
  position in that stock (entry or hold). The model trains and predicts on candidate
  rows only. Arm B is descriptive and does not affect the verdict.
- Stitched returns run from the first test day (start of block 2) to the last dev
  day. The first test day earns from a flat position. Buy-and-hold and the
  z-score rule are cut to exactly the same days.
- Shuffled-label control: 50 runs, shuffle_seed 0 to 49. The threshold is
  numpy percentile 95 of those 50 Sharpes (linear interpolation).
- The script checks the v2 data hash against its manifest before doing anything.
- Ledger rows (empty window, entry, exit and sharpe_before_costs): gbm_arm_a_v5
  and gbm_meta_arm_b_v5, with sharpe_after_costs and max_drawdown.
- The script writes ledger/ml_v5_output.txt first, refuses to run if it exists,
  and runs once. No feature, label, model, margin or block count changes after
  seeing the output.