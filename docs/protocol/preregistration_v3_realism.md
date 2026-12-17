# Pre-registration: realism upgrade (Part 6)

**Date committed:** 2026-12-17
**Scope:** no new strategy. This study tests whether the pairs and z-score results survive realistic trading constraints.

## Why this study exists
The v2 pairs run selected 0 pairs under BH at q = 0.05, so no pair reached the trading period. The v1 z-score result was a NO EDGE verdict computed with long-only positions and no borrow cost. Part 6 asks what changes when the rules are closer to what an Indian trader faces. It does not search for a new edge.

## Hypotheses (falsifiable)
H1. Adding a short leg with a realistic borrow fee cuts the Sharpe of any long-short strategy by more than 0.1 relative to the frictionless version.
H2. The vectorized engine (`pair_returns`) and an event-driven engine that trades bar by bar give the same daily returns, to within 1e-9, on the same positions.
H3. Circuit-limit days (price moves hitting the exchange band) cause fills that the vectorized engine assumes happen at the close. Counting them gives a count that is greater than zero on the 38-stock universe.

## Assumptions fixed now (CHECK each)
- Borrow fee for shorting: 0.5% per year, flat, on the short leg's value, charged daily. This is an assumption, not a measured rate. CHECK: find an NSE/broker source before using it, or mark the value as a placeholder in the README.
- Circuit band: the exchange's daily price band for each stock, read from the data where possible. CHECK: the data has no band field; I will use a fixed 20% band as a stand-in and state it as such.
- A trade that hits a circuit day is not filled, and is carried to the next day. It counts as a missed trade in the output.
- Shorting is allowed only in the pairs study. The z-score study stays long-only.

## Data
Same frozen v2 data (`data/raw/prices_v2.parquet`, hash d7ce6c35a2182e8d99c7343f78282a3c2c09e7d3567fc85b673dcc0e684c7b9b). No refreeze. No new downloads.

## Test design
- H1: rerun the v1 z-score result and the pairs strategy, once with borrow cost zero and once with 0.5%/yr. Compare Sharpes.
- H2: a synthetic test on random prices (no real data), so the check is not tuned on the real period.
- H3: count circuit days on the formation period only, then report on the trading period once.
- The trading period 2023-2025 is looked at once for H1 and H3 together. Any second look is written down in the README.

## Settings and trial count
Each borrow assumption (0% and 0.5%/yr) and each circuit assumption counts as a separate trial in `ledger/trials.csv`. Record each run, including the baseline.

## Pass/fail rule
- H1 supported if the Sharpe drop from borrow cost is greater than 0.1.
- H2 supported if the max absolute difference in daily returns is below 1e-9 on synthetic data.
- H3 supported if the circuit-day count on the trading period is greater than zero.
A failed hypothesis is reported as a failed hypothesis. No threshold is changed after seeing results.

## Known weaknesses, stated in advance
- Borrow rate and circuit band are assumptions, not measured values.
- The event-driven engine is only as honest as the order rules written for it.
- Survivorship bias from the 38-stock universe remains.

## Decisions fixed before the run (2026-12-17)
- H1 object: forced pair HDFCBANK.NS / ICICIBANK.NS, not a finding. Beta and alpha
  fitted by ols_hedge on 2020-01-01 to 2022-12-31 only. pair_positions defaults
  (window 30, entry 1.5, exit 0.0). Test period 2023-01-01 to 2025-12-30.
- H1 measure: Sharpe with borrow 0 minus Sharpe with borrow 0.5%/yr, both after
  trading costs. H1 holds if the difference is above 0.1.
- H3 measure: circuit_days on all 38 v2 stocks, band 20%, test period. Holds if count > 0.
  Close-to-close only, so the count is a lower bound.
- Extra, descriptive only: pair Sharpe with a 1-day fill delay.
- One run. Output saved to ledger/realism_v3_output.txt. No rerun, no setting changes.
- Borrow 0.5%/yr and band 20% are placeholders, not measured.