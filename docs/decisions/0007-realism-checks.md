# ADR 0007: Realism checks, run once, reported as they came out

## The problem (Context)
Part 5 selected 0 pairs, so a pairs strategy had nothing real to test. I still
needed to check three things about the engine and about realistic trading: do
two independent engines agree, does borrow cost matter, and do circuit limits
ever bind.

## What I chose (Decision)
- Per-leg costs and a short-leg borrow cost in `pair_net_returns`.
- An independent event-driven engine (`engine_events.py`) that loops day by day
  and imports nothing from the vectorized engine.
- `circuit_days` and `delay_positions` in `realism.py`.
- One run on 2023-2025, on a forced pair (HDFCBANK/ICICIBANK, beta fitted on
  2020-2022). Decisions were written into the pre-registration before the run.
  Output is saved in `ledger/realism_v3_output.txt`.

While building this I found that `pair_returns` used same-day prices for its
leg weights. That is look-ahead. The weights are now shifted by one day. No
reported result depended on the old version, because Part 5 produced no pair.

## Result
- H1 (borrow cuts Sharpe by more than 0.1): FAILS. Cut was 0.019.
- H2 (engines agree within 1e-9): HOLDS. Gap was 0 on random and real data.
- H3 (circuit days above 0): FAILS. 0 days on 38 stocks.
- Net Sharpe 0.290 (gross 0.573), max drawdown -14.1%. One-day delay: 0.204.

## Other choices I did not pick (Alternatives)
- **Change the z-score strategy to add shorts.** It already has a verdict.
- **Rerun with other borrow rates or bands.** That would spend the single look.

## What gets easier and what gets harder (Consequences)
Easier:
- Two engines checking each other catches timing bugs. It caught one.
Harder, and not solved:
- Borrow 0.5%/yr and the 20% band are placeholders, not measured. H1 and H3
  are conditional on them.
- Both engines assume the same convention (fill at the close), so they could
  agree and both be wrong.
- `circuit_days` is a lower bound: no intraday data, and float rounding can miss
  a move exactly at the band.
- Costs are charged on daily weight drift, which overstates cost.
- `pair_returns` weights use a/(a+beta*b), not the log-hedge weighting.
- The pair is forced, not selected. Its Sharpe is not evidence of an edge.