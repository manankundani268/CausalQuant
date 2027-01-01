# ADR 0015: Is the best of everything I tried better than buy-and-hold?

## The problem (Context)
I tried many strategies, so the best Sharpe among them can look good by luck. The
Deflated Sharpe gives a rough penalty but mixes different strategies and periods. White's
Reality Check asks the question directly: after searching over all of them, is the best
one better than the benchmark?

## What I chose (Decision)
`docs/protocol/preregistration_v10.md` fixed the test before the run: the statistic is the
maximum over strategies of sqrt(n) times the mean daily excess return over equal-weight
buy-and-hold, with a circular block bootstrap (block 20, 2000 resamples, seed 0, centred
at the sample means), reject only if p < 0.05. Two families were tested separately:
RC-1 (the 18 z-score settings, 5 stocks, 2020 to 2022, after costs) and RC-2 (Part 8
model A, Part 10 arms B, C, D and the z-score rule, 38 stocks, the same 623 days, after
costs). The Part 9 nets were left out because re-running them takes about 15 minutes each.
This was a recomputation of fixed, already spent code, not a new look. The script first
checked that Arm A reproduced Sharpe 1.061 and would have stopped otherwise.

## The result
Both families: **cannot reject** (RC-1 p = 1.000, RC-2 p = 0.999), as predicted in the
pre-registration. Every strategy had a negative mean excess return:

- RC-1: from -7.84 to -11.02 bps/day, best z30_-1.5_0.5. Statistic -0.021.
- RC-2: A -11.12, B -12.65, C -12.08, D -11.22, Z -9.32 bps/day. Statistic -0.023.

## Other choices I did not pick (Alternatives)
- **Hansen's SPA test.** More refined, but the answer here is already clear.
- **Include the nets.** It would have added about 30 minutes for a family that fails
  the same rule.
- **Count the Reality Check as a trial.** It re-tests existing strategies and adds no
  ledger rows.

## What gets easier and what gets harder (Consequences)
Easier:
- The "I tried many things" question has a direct answer, not only a penalty.

Harder, and not solved yet:
- **The pre-registration and the output were committed together, after the run**
  (commit 5dc3a74, "final few commits"), so git history does not prove the
  pre-registration came first.
- The result is uninformative about timing skill. The strategies are long-only and partly
  invested, and the benchmark is fully invested in a rising market, so most of the negative
  excess is likely exposure. I did not measure that.
- The benchmark has no costs while the strategies are after costs, which handicaps them.
- Arms A to D are variants of one model, so RC-2 has fewer independent strategies than five.
- RC-1's grid was chosen after v1, and both families cover development data only (2020 to
  2022). The 2026 holdout is not part of them.
- The nets are excluded, so the search space is not everything I tried.