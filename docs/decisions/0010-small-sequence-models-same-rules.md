# ADR 0010: Small sequence models, five seeds, same honest rules

## The problem (Context)
An LSTM or TCN is far more flexible than a z-score or a 100-tree boosting model,
but my data is the same: about 747 days of 38 stocks that move together. A net
can memorise noise. Random initialisation is also a new source of luck, because
one lucky seed can look like an edge.

## What I chose (Decision)
Everything was fixed in `docs/protocol/preregistration_v6.md` before any net code.

| Piece | What it does, in simple words |
|---|---|
| `make_windows` | For each stock-day, the last 20 days of return and volatility. Cut-the-future tested. |
| `LSTMNet`, `TCNNet` | Two small fixed nets. The TCN pads on the left only, so it never sees tomorrow. It sees 15 days, the LSTM sees 20 (tested with gradients). |
| `fit_predict_proba` | One fixed training recipe: 20 epochs, no tuning, no early stopping, inputs standardised on training rows only. |
| `seq_walk_forward` | Same folds, purge, embargo and trading rule as Part 8. |
| `exposure` | Share of stock-days held and share of days with a position. |

Each net ran 5 seeds, and the result is the median seed, not the best. The run first
re-ran boosting and had to reproduce 1.061 before any net was trained. The shuffled
control used 20 runs per net.

## The result
Buy-and-hold on the same 623 days: Sharpe 2.009. Boosting re-run: 1.061 (15.5% of
stock-days held, 90.7% of days with a position).

| | LSTM | TCN |
|---|---|---|
| Median-seed Sharpe after costs | 0.666 | -0.239 |
| Seed Sharpes | -0.133 to 0.998 | -0.308 to 0.351 |
| 95% bootstrap interval | [-0.583, 1.885] | [-1.000, 0.518] |
| Shuffled mean / 95th pct / max | -0.140 / 0.003 / 0.062 | -0.232 / 0.400 / 0.787 |
| Exposure (stock-days / days) | 17.5% / 90.7% | 9.7% / 79.1% |
| Verdict | NO EDGE | NO EDGE |

The LSTM passed only the shuffled-label rule. The TCN failed all three.

## Other choices I did not pick (Alternatives)
- **Report the best seed.** The best LSTM seed (0.998) would look much better than the
  median, and would be luck.
- **Tune epochs or width.** About 750 days would make tuning mostly noise.
- **50 shuffled runs per net.** Too slow on a laptop CPU, so I used 20.

## What gets easier and what gets harder (Consequences)
Easier:
- A new architecture can reuse the windows, the purge, the seed rule and the exposure printout.
- Exposure is now printed for every arm.

Harder, and not solved yet:
- The shuffled control is not like-for-like. Boosting's shuffled floor was +0.406, but the
  nets' were negative. I think shuffled nets are near-idle books paying costs, but I did not
  print shuffled exposure, so this is unmeasured. A better control would match exposure.
- The TCN sees 15 days and the LSTM sees 20, so I cannot separate architecture from window.
- 5 seeds and 20 shuffled runs are coarse.
- The data is the same tiny, correlated sample, so memorising noise remains the main risk.
- Two architectures were tested, so a pass would have been a hint, not a finding.
- The walk-forward code was committed after the lock commit but before the run, and was not
  changed after the smoke run.
- The ledger rows were written by the script (27 trials). The Deflated Sharpe still mixes
  strategies, so it is a penalty, not an exact correction.