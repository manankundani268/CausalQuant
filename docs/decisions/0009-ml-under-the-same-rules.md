# ADR 0009: Let a model pick the trades, under the same honest rules

## The problem (Context)
A boosting model has more freedom than a z-score rule, so it can find patterns
that are only luck. Barrier labels also look up to 10 days ahead, so ordinary
splits leak the test period into training.

## What I chose (Decision)
Everything was fixed in `docs/protocol/preregistration_v5.md` before any code.

| Piece | What it does, in simple words |
|---|---|
| `make_features` | 5 features from past data only (ret1, ret5, ret20, vol20, z20). |
| `triple_barrier` | Label 1 if the price hits +1.5 vols first within 10 days, else 0. Stores t1, the day the label was decided. |
| `purged_train_index` | Drops training rows whose label ends in the test block, plus a 10-day embargo. |
| `ml_walk_forward` | Fixed boosting model, expanding folds, long if probability beats the training base rate by 0.05. |
| Shuffled-label control | The same pipeline 50 times with training labels shuffled. Shows what noise earns. |

No tuning at all: one model setting. Arm B (meta-labeling) was descriptive only.

## The result
Arm A Sharpe 1.061, buy-and-hold 2.009 on the same days, interval [-0.146, 2.378].
Shuffled labels: mean 0.406, 95th percentile 1.029, max 1.520. Verdict: **NO EDGE**.
Only rule 3 passed, and barely. Arm B scored 0.118. The plain z-score rule scored 0.972
on the same days.

## Other choices I did not pick (Alternatives)
- **Tune the model.** About 2 years of data would make tuning mostly noise.
- **Ordinary k-fold.** Overlapping labels would leak the test period.
- **Count Arm B in the verdict.** It is a second try at the same data.

## What gets easier and what gets harder (Consequences)
Easier:
- A new model can reuse the features, labels, purge and shuffled control.
- The shuffled control gives a no-signal floor, not just a zero.

Harder, and not solved yet:
- The shuffled floor is not zero (0.406), because a long-only rule earns market drift.
  I did not print exposure, so I cannot say how much of 0.406 is that.
- 50 shuffled runs is a coarse test.
- 38 stocks move together, so the effective sample is far smaller than the row count.
- 2023-2025 is contaminated by v1 and by the Part 6 forced pair, and Part 8 never
  touched it, so it is still unspent for ML.
- The ledger rows were written by the script, as in ADR 0008.