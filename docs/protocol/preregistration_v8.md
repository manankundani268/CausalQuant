# Pre-registration v8: batched engine speed-up

**Date committed:** 2026-12-26

## Claim allowed
"<batched engine> is X times faster than <baseline> on <hardware>, <library versions>",
only if the agreement gate passed. No claim about strategy performance. No ledger rows.

## What is timed (synthetic prices, seed 0, 747 days x 38 stocks, no real data)
A. Single-asset engine plus Sharpe: S random strategies (positions in -1, 0, 1)
   for S in 1, 10, 100, 1000, 10000, stock S0, costs 12 bps buy and 10 bps sell.
B. Null model: n random +1/-1 portfolio books on all 38 stocks, zero costs,
   Sharpe each, for n in 200, 1000, 5000, in chunks of 250.

## Baselines and versions
pandas-loop (backtest.net_returns / portfolio_returns per strategy, Series building
excluded from the timing), numpy-batch, torch-cpu-f64, and only on Colab torch-gpu-f64
and torch-gpu-f32 (compute only, and including host-to-device transfer for A).
The pandas loop is run only up to 1000 strategies.

## Method
One warm-up call, then the median of 5 perf_counter repeats. GPU calls are
synchronised before and after. Every row is printed, including rows where the
batched version is slower.

## Agreement gate (before any timing; failure means no timing is reported)
20 random strategies: numpy-batch vs pandas, max abs difference of returns <= 1e-12.
torch float64 vs numpy: returns <= 1e-12, Sharpe <= 1e-9. torch float32 vs numpy:
Sharpe <= 1e-3.

## Reporting
Hardware label, CPU or GPU name, Python, numpy, pandas and torch versions are in the
output file. Laptop and Colab numbers go in separate tables. The output file is
written once per label.