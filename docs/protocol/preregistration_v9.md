# Pre-registration v9: the 2026 forward holdout

**Date committed:** 2026-12-27
**Written before any 2026 price was downloaded.**

## Question
Do the strategies I built show any edge on a year of prices that no earlier part has seen?

## Holdout data
The 38 stocks of configs/universe_v2.yaml. Evaluation days: 2026-01-01 to 2026-12-31.
Downloaded once, on or after 2027-01-01, by scripts/freeze_holdout.py into its own file
(data/raw/prices_holdout_2026.parquet) with its own manifest and SHA-256 hash. The download
starts on 2025-12-31 to bridge the one trading day missing from the v2 file. The run script
checks the hash first. The live-job files in live/ are never used.

## Frozen strategies (five, no others)
1. Z-score rule (window 20, entry -1.0, exit 0.0), applied to all 38 stocks.
2. Part 8 boosting model (Arm A).
3. Part 9 LSTM, median of seeds 0 to 4.
4. Part 9 TCN, median of seeds 0 to 4.
5. Part 10 conformal rule (Arm C, alpha 0.10, 25% calibration).
Features, labels, model settings, thresholds, purge and embargo are exactly those fixed
in preregistration_v5, v6 and v7. Nothing is tuned.

## Training (one fit, no retraining during 2026)
Fit once on the v2 prices from 2020-01-01 to 2025-12-30. Labels whose end date falls on
or after 2025-12-31 are dropped. Features for 2026 rows use earlier prices as look-back.
Conformal calibration uses the latest 25% of training dates, as in v7.

## Trading rule and costs
Unchanged: a decision at the close of day t earns the return of day t+1, equal weight over
38 stocks, 12 bps buy and 10 bps sell. Positions decided on 2025-12-31 are allowed. The
first evaluated return day is the first trading day of 2026.

## Benchmark
Equal-weight buy-and-hold over the same days, no costs.

## Shuffled-label control
Each strategy except the z-score rule is repeated with shuffled training labels:
50 shuffles for boosting and conformal, 20 for each net (initialisation seed 0).
Threshold = numpy 95th percentile (linear). Mean exposure of the shuffled runs is printed.

## Pass rule (each strategy separately, written before any number)
PASS only if ALL hold: (1) Sharpe after costs is above the benchmark Sharpe;
(2) the 95% block-bootstrap interval has a lower end above 0; (3) Sharpe is at or above
the shuffled 95th percentile (the z-score rule has no shuffled control, so it must pass
rules 1 and 2 only). Five strategies are tested, so a single PASS is a hint to replicate
and not a finding. Otherwise NO EDGE.

## Prediction recorded before any number
NO EDGE for all five strategies.

## Printed for every strategy
Sharpe, interval, max drawdown, exposure (stock-days and days with a position), benchmark.

## Trial count
Five rows are added to ledger/trials.csv by the script (30 to 35). The script writes
ledger/holdout_v9_output.txt first, refuses to run if it exists, and runs once.
The holdout is spent after one look. No retry and no tuning on 2026.

## Known limits (stated in advance)
- About 245 days: the Sharpe standard error is near 1.0, so this can fail to reject an
  edge but cannot prove one.
- The 38 tickers were chosen in late 2026 from companies that survived, so the test is
  not free of survivorship bias.
- The stocks move together, so the effective sample is smaller than it looks.
- Yahoo prices can be revised, which is why the file is frozen and hashed.
- Five strategies share the same year, so their results are not independent.