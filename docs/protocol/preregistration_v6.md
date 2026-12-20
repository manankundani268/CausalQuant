# Pre-registration v6: LSTM and TCN under the same rules

**Date committed:** 2026-12-21
**Data hash (v2, 38 stocks):** d7ce6c35a2182e8d99c7343f78282a3c2c09e7d3567fc85b673dcc0e684c7b9b

## Question
Does a small sequence model, fed the last 20 days of raw history, beat
equal-weight buy-and-hold after Indian delivery costs on blocks it has never
seen, and does it beat what the same pipeline earns with shuffled labels?

## Data used
Development period only: 2020-01-01 to 2022-12-31, all 38 stocks pooled.
2023-01-01 to 2025-12-30 is NOT touched. It is already contaminated
(z-score in v1, forced pair in Part 6).

## Labels, splits, trading rule (unchanged from v5)
Triple-barrier label (1.5 x vol20, 10-day horizon, 1 if the upper barrier is
hit first, else 0), the same 6 date blocks, expanding folds, the same purge and
10-day embargo, equal weight over 38 stocks, costs 12 bps buy and 10 bps sell.
A stock is held from the close of day t if predicted probability is above the
training base rate + 0.05. The engine shifts positions by one day.

## Input
For each (date t, stock): the last 20 days (t-19 to t) of two channels:
ret1 and vol20. Rows with any missing value are dropped. Each channel is
standardised with the mean and std of that fold's training rows only.
Nothing after day t enters a row.

## Models (fixed, no tuning)
- LSTM: 1 layer, hidden size 16, final hidden state -> Linear(16, 1).
- TCN: 3 causal convolution layers, 8 channels, kernel 3, dilations 1, 2, 4,
  ReLU, output at the last time step -> Linear(8, 1). Left padding only.
- Both: sigmoid output, binary cross-entropy, Adam, learning rate 0.001,
  weight decay 0.0001, batch size 256, exactly 20 epochs, no early stopping,
  no validation split. torch.set_num_threads(1) for reproducibility.
These values are not changed after seeing any number.

## Seeds
5 initialisation seeds (0 to 4) for each architecture. Each seed gives its own
stitched Sharpe. The reported Sharpe is the MEDIAN of the 5. The best seed is
never reported as the result.

## Comparator and pipeline check
The v5 boosting model (Arm A, unchanged) is re-run first. It must reproduce
Sharpe 1.061 to three decimals. If it does not, the script stops before
training any net and nothing is spent. Its exposure is printed for the first time.

## Exposure (printed for every arm)
Share of stock-days held, and share of days with at least one position.

## Benchmark
Equal-weight buy-and-hold, no costs, on exactly the stitched test days.

## Shuffled-label control
20 runs per architecture: training labels shuffled (shuffle seed 0 to 19),
initialisation seed 0. Threshold = numpy percentile 95 of the 20 Sharpes
(linear interpolation). This is coarser than v5 (50 runs) because nets are slow.

## Pass/fail rule (each architecture separately, written before any number)
PASS only if ALL hold:
1. Median-seed Sharpe after costs is above the buy-and-hold Sharpe.
2. The 95% block-bootstrap interval of the return series of the median-Sharpe
   seed has a lower end above 0.
3. Median-seed Sharpe is at or above the shuffled-label 95th percentile.
Otherwise NO EDGE. Nothing changes after seeing the result.
Two architectures are tested, so one PASS would be a hint to replicate,
not a finding.

## Trial count
Each architecture adds one row to ledger/trials.csv (its median-seed Sharpe).
Seeds and shuffled runs add no rows. The ledger goes from 25 to 27. The script
writes the rows itself, writes ledger/seq_v6_output.txt first, refuses to run
if that file exists, and runs once.

## Known limits (stated in advance)
- About 747 days of 38 stocks that move together: far too little data for a
  net, so memorising noise is the main risk.
- The nets see the same price history the 5 boosting features summarise, so
  extra shape detail is unlikely to add information.
- 5 seeds and 20 shuffled runs are coarse; the shuffled floor is not zero
  because a long-only book earns market drift (0.406 in v5).
- The architectures, window and epochs are my choices, made after v1 to v5.
- Survivorship bias; the v2 parquet is gitignored, so others cannot verify the hash.


## Decisions fixed before the run
- Windows and features are built from dev prices (to 2022-12-31) only.
- Run order: (1) boosting Arm A re-run, which must reproduce 1.061 within 0.0005,
  otherwise the script stops before any net is trained; (2) LSTM, 5 seeds;
  (3) LSTM, 20 shuffled runs; (4) the same two steps for the TCN.
- Median seed: the 3rd of the 5 Sharpes sorted ascending. The bootstrap interval
  uses that seed's return series. All 5 seed Sharpes are printed.
- Exposure is measured on the stitched test days and printed for the boosting
  re-run and for the median seed of each net.
- Shuffled runs: initialisation seed 0, shuffle seeds 0 to 19.
- Ledger rows (empty window, entry, exit, sharpe_before_costs): lstm_v6 and tcn_v6,
  each with the median-seed Sharpe after costs and its max drawdown.
- The script has a --smoke mode (1 seed, 2 shuffled runs, 1 epoch). It prints
  only timings and "ok", writes no file and no ledger row, and does not count
  as the run. Real mode writes ledger/seq_v6_output.txt only after everything
  is computed, refuses to run if it exists, and runs once.
- No architecture, window, epoch, seed or threshold changes after seeing the output.