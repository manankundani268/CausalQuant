# Pre-registration v7: conformal prediction and a regime filter

**Date committed:** 2026-12-26
**Data hash (v2, 38 stocks):** d7ce6c35a2182e8d99c7343f78282a3c2c09e7d3567fc85b673dcc0e684c7b9b

## Question
If the Part 8 boosting model may only trade when a conformal prediction set
says "up" and nothing else, does it beat equal-weight buy-and-hold after
Indian delivery costs? Does the 90% coverage target hold? Does behaviour
differ between calm and stressed days?

## Data used
Development period only: 2020-01-01 to 2022-12-31, 38 stocks pooled.
2023-01-01 to 2025-12-30 is NOT touched (already contaminated).

## Unchanged from v5
Features, triple-barrier labels, the 6 date blocks, expanding folds, purge
(label end date t1 before the test start) and 10-day embargo, costs 12 bps
buy and 10 bps sell, the fixed boosting model (100 trees, depth 3, learning
rate 0.05, random_state 0), equal weight over 38 stocks.

## Conformal rule (fixed)
In each fold, take the purged training rows. The latest 25% of their dates
are the calibration rows. The fit rows are the earlier ones, stopping 10
training dates before calibration starts, and each fit row's label must end
before calibration starts. The model is fitted on the fit rows only.
Class-conditional split conformal, alpha = 0.10: for each class c, the score
of a calibration row is 1 - (probability of class c), and the threshold is
the ceil((n_c + 1) * 0.9)-th smallest score among the n_c calibration rows of
class c (infinite if that index exceeds n_c, so the class is always in the set).
A test row's set contains class c if 1 - p_c is at or below that threshold.
The stock is held from the close of day t only if its set is exactly {1}.
Empty sets and {0, 1} sets mean flat.

## Regime rule (fixed)
Market series = equal-weight daily return of the 38 stocks. Market vol on day t
= std of the last 20 market returns ending on day t. A day is STRESSED if that
vol is above the 75th percentile (numpy linear) of market vol over the fold's
training days (dates before the first test date minus 10 trading days);
otherwise CALM. A return earned on day t+1 gets the regime of day t.
This is a threshold rule, not an HMM: HMM libraries return smoothed
probabilities that use the future, and a forward-only HMM adds a lot of code
for no clear gain.

## Arms
- Arm A (pipeline check): the Part 8 model (ml_walk_forward), unchanged. It must
  reproduce Sharpe 1.061 within 0.0005, otherwise the script stops. Its
  exposure is printed.
- Arm B (descriptive control): same reduced fit set as Arm C, v5 rule
  (probability above the fit-rows base rate + 0.05). Isolates the effect of
  conformal from the effect of fitting on fewer rows.
- Arm C (the verdict arm): the conformal rule above.
- Arm D (descriptive): Arm A with every position set flat on stressed days.
- Also descriptive: Sharpe of Arm A, Arm C and the z-score rule (20, -1.0, 0.0),
  each split into calm-day and stressed-day returns.

## Benchmark
Equal-weight buy-and-hold, no costs, on exactly the stitched test days
(start of block 2 to the last dev day).

## Shuffled-label control (Arm C only)
50 runs of the full conformal pipeline with the training labels (fit and
calibration rows together) shuffled, shuffle seed 0 to 49. Threshold = numpy
95th percentile of the 50 Sharpes. Mean exposure of these runs is printed.

## Coverage (reported, not part of the verdict)
Per fold and stitched, the share of labelled test rows whose true class is in
the set, separately for class 0 and class 1. "Coverage holds" is claimed only
if both stitched values are within 0.05 of 0.90.

## Pass/fail rule (Arm C only, written before any number)
PASS only if ALL hold:
1. Stitched Sharpe after costs is above the buy-and-hold Sharpe.
2. The 95% block-bootstrap interval has a lower end above 0.
3. Sharpe is at or above the 95th percentile of the 50 shuffled runs.
Otherwise NO EDGE. Nothing changes after seeing the result.

## Trial count
Arms B, C and D each add one row to ledger/trials.csv. Descriptive arms still
count as trials. The ledger goes from 27 to 30. Shuffled runs, coverage and the
regime table add no rows. The script writes the rows itself, writes
ledger/regime_conformal_v7_output.txt first, refuses to run if it exists,
and runs once. No EM-fitted Kalman filter is part of this run; if built later,
it gets its own pre-registration.

## Known limits (stated in advance)
- Conformal coverage needs exchangeable rows. Prices drift and the 38 stocks
  move together, so 90% is a target to measure, not a guarantee.
- The calibration set is small (fold 1 has about 900 rows, about 25 days).
- Conformal can only reduce trading, not create signal. Low exposure with no
  Sharpe gain is the expected result.
- The reduced fit set makes Arm B differ from Arm A; that is why Arm B exists.
- alpha 0.10, calibration share 25% and the 75th-percentile regime threshold
  are my choices, made after seeing v1 to v6.
- Survivorship bias; the v2 parquet is gitignored, so others cannot verify the hash.


## Decisions fixed before the run
- Features, labels, regime flags and all folds use dev prices (to 2022-12-31) only.
- Regime flags are per return day. The flag for day s compares market vol at the close
  of day s-1 with the 75th percentile of the fold's training-day vol. Days before the
  first test block are never flagged.
- Arm D positions = Arm A positions, set to 0 on day t if the flag for day t+1 is true
  (known at the close of day t).
- Run order: (1) Arm A, which must reproduce 1.061 within 0.0005 or the script stops;
  (2) Arm B; (3) Arm C; (4) Arm D; (5) 50 shuffled runs of Arm C.
- Stitched coverage for class c = sum(fold coverage x fold class count) / total class count.
  "Coverage holds" needs both stitched values within 0.05 of 0.90.
- If Arm C holds no position at all, its interval is reported as [0, 0] and its verdict
  is NO EDGE.
- The regime table gives calm-day and stressed-day Sharpe (with day counts) for Arm A,
  Arm C and the z-score rule. It is descriptive only.
- Ledger rows (empty window, entry, exit, sharpe_before_costs): gbm_fit75_arm_b_v7,
  conformal_arm_c_v7, gbm_calm_only_arm_d_v7, each with Sharpe after costs and max drawdown.
- The script has a --smoke mode (2 shuffled runs). It prints only timings and "ok",
  writes no file and no ledger row, and does not count as the run. Real mode writes
  ledger/regime_conformal_v7_output.txt only after everything is computed, refuses to
  run if it exists, and runs once.
- No setting, threshold, alpha or arm changes after seeing the output.