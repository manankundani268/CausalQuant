# ADR 0008: Pick the setting on past data, test it on the next block, and measure luck

## The problem (Context)
In v1 I chose one setting by hand and tested it. If I let the computer pick the
best of 18 settings, a good result could be luck: with 18 tries, one will look
good by chance. I need a test that picks the setting using only the past, and a
number that says how often "best on the past" fails on the future.

## What I chose (Decision)
Everything was fixed in `docs/protocol/preregistration_v4.md` before the run.

| Piece | What it does, in simple words |
|---|---|
| `grid_returns` | Runs all 18 settings once and stores each daily return series. |
| `walk_forward_fit` | 6 blocks. Train on blocks 1..i (last 30 days ignored), pick the best, test on block i+1. Stitch 5 test blocks. |
| `purged_kfold_picks` | Test each block once, training on the others minus 30 days around the test block. Shows if picks are stable. |
| `pbo` | Probability of backtest overfitting (CSCV, 8 blocks, 70 splits): how often the best-in-sample setting ranks below the middle out-of-sample. |
| `risk_overlay` | Shrinks returns when recent volatility is high and stops after a 15% drawdown. Uses only past returns. Descriptive only. |

Pass needed all three: Sharpe above buy-and-hold on the same days, bootstrap
lower end above 0, PBO below 0.5. The run script writes its output file and the
ledger rows itself, and refuses to run twice.

## The result
Walk-forward Sharpe 0.635, interval [-0.369, 1.656], buy-and-hold 1.709 on the
same days, PBO 0.529. Verdict: **NO EDGE**. The five folds picked four different
settings. The overlay (descriptive) gave Sharpe 0.495 and max drawdown -10.1%.

## Other choices I did not pick (Alternatives)
- **Fit on all of 2020-2025.** More folds, but no untouched data left.
- **Add settings after seeing results.** This is the mistake the project avoids.
- **Count the overlay as a strategy.** It only scales returns and cannot create an edge.

## What gets easier and what gets harder (Consequences)
Easier:
- Any new strategy can go through the same fit, test and PBO steps.
- The ledger now has 23 counted trials, so the Deflated Sharpe is penalised.

Harder, and not solved yet:
- The grid came after I had seen v1, so even the 18 settings are a choice I made
  with some knowledge. PBO measures this, but it cannot remove it.
- About 620 test days give a Sharpe standard error near 0.6. This test can fail
  to reject an edge, but it can never prove one.
- The overlay ignores the cost of resizing, so it flatters the result.
- The ledger rows were written by the script, not by hand. That changes ADR 0004.
  The DSR still mixes Sharpes of different settings, so it is not a clean correction.
- 2023-2025 was not touched in Part 7, but it is already contaminated for the
  (20, -1.0, 0.0) setting because v1 ran on it.