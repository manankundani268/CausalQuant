# ADR 0011: Conformal prediction and a regime filter, same honest rules

## The problem (Context)
A model gives a score, not a decision. Conformal prediction turns the score into a set
of allowed answers with a coverage target. I also wanted to know if behaviour differs
between calm and stressed days. Both ideas have a leak risk: calibration rows must not
overlap fit rows, and regime flags must not use the future.

## What I chose (Decision)
Everything was fixed in `docs/protocol/preregistration_v7.md` before any code.

| Piece | What it does, in simple words |
|---|---|
| `fit_cal_masks` | Splits purged training rows by time: early rows fit the model, the latest 25% calibrate. No fit label ends inside the calibration period. |
| `conformal_sets` | Class-conditional conformal at 90%. A stock is held only if its set is exactly {1}. |
| `conformal_walk_forward` | Same folds, purge and costs as Part 8. Also returns per-fold coverage. |
| `stressed_flags` | A day is stressed if market vol is above the 75th percentile of the fold's training days. A threshold rule, not an HMM, because HMM libraries return smoothed probabilities that use the future. |
| `flat_when_stressed`, `regime_sharpes` | Descriptive: go flat before stressed days, and split Sharpe by regime. |

Arm A re-ran Part 8 and had to reproduce 1.061. Arm B (same fit rows, v5 rule) isolates
the effect of conformal from the effect of fitting on fewer rows. Arm C was the verdict
arm. Arm D and the regime table were descriptive. The shuffled control had 50 runs and
printed its exposure.

## The result
Buy-and-hold on the same 623 days: Sharpe 2.009.

| Arm | Sharpe | Max drawdown | Exposure (stock-days / days) |
|---|---|---|---|
| A: Part 8 model | 1.061 | -3.4% | 15.5% / 90.7% |
| B: fit on 75% rows, v5 rule | -0.114 | -8.0% | 16.2% / 97.1% |
| C: conformal (verdict) | 0.515 | -2.7% | 8.8% / 85.7% |
| D: A, flat on stressed days | 1.000 | -3.4% | 15.3% / 85.9% |

Arm C interval [-0.787, 2.014]. Shuffled Arm C: mean -0.080, 95th percentile 0.568,
max 1.191, mean exposure 10.3%. Stitched coverage 0.915 (class 0) and 0.900 (class 1);
per fold it ranged from 0.808 to 0.971. Only 42 of 623 days (6.7%) were stressed.
Verdict: **NO EDGE**. All three rules failed (rule 3 by 0.05).

## Other choices I did not pick (Alternatives)
- **Plain conformal.** The labels are imbalanced, so it could reach 90% by always
  including the majority class.
- **An HMM regime model.** Smoothed probabilities leak the future.
- **Compare Arm C only with Arm A.** The fit rows differ, so I added Arm B.

## What gets easier and what gets harder (Consequences)
Easier:
- Any model's scores can go through the same calibration and coverage report.
- The shuffled control now prints exposure.

Harder, and not solved yet:
- Arm B scored -0.114 against Arm A's 1.061 by changing only the training rows. Part 8's
  result depends on the training set, so treat 1.061 as one draw, not a stable number.
- Conformal assumes exchangeable rows. Prices drift and the 38 stocks move together, so
  coverage that holds in aggregate is not a guarantee. Per-fold coverage is noisy.
- The stressed threshold includes the 2020 crash, so it flagged 6.7% of test days, not
  25%. The regime Sharpes rest on 42 days and are descriptive.
- Arm C minus Arm B is +0.63, from one run with a standard error near that size.
- The ledger rows were written by the script (30 trials). The Deflated Sharpe still
  mixes strategies, so it is a penalty, not an exact correction.
- The regime and conformal code was committed before the lock commit, and was not changed
  after the smoke run.
  