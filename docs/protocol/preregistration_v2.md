# Pre-registration: cointegration pairs trading, v2

**Data hash:** d7ce6c35a2182e8d99c7343f78282a3c2c09e7d3567fc85b673dcc0e684c7b9b
**Data file:** data/raw/prices_v2.parquet (manifest: manifests/prices_v2.yaml)

## Hypothesis
Pairs of NSE stocks that are cointegrated in 2020-2022 (after correcting for
testing many pairs) still mean-revert in 2023-2025, and a portfolio trading
them earns a Sharpe above equal-weight buy-and-hold of the same 38 stocks,
after costs.

## Universe
38 NSE stocks in 7 sectors, as listed in configs/universe_v2.yaml.
Daily prices from 2020-01-01 to 2025-12-30.
Known bias: all are today's large, successful companies (survivorship bias).

## Formation period
2020-01-01 to 2022-12-31. All pair selection, hedge ratios and settings are
decided using only this period.

## Trading period
2023-01-01 to 2025-12-30. Looked at once, at the end, after every setting is
frozen. If I look at it more than once, I will say so in the README and treat
the result as development data.

## Pair selection (fixed now)
1. Test every pair (38 x 37 / 2 = 703) with the Engle-Granger test, on
   formation-period prices only.
2. Multiple-testing correction: Benjamini-Hochberg, false discovery rate 5%,
   applied to all 703 p-values. About 35 pairs would pass an uncorrected 5%
   test by pure luck; the correction exists to remove them.
   Reason for BH over Bonferroni: Bonferroni (0.05/703, about 0.00007) is so
   strict it would likely leave no pairs at all.
3. Keep only pairs whose half-life of mean reversion, estimated on the
   formation period, is between 5 and 60 trading days.
4. Hedge ratio: OLS slope on formation-period log prices, fixed for the whole
   trading period (no refitting).
5. If no pair survives, the result is "no pairs found" and the strategy fails.
   I will not loosen the thresholds.

## Settings to try (development, formation period only)
- z-score lookback: 30, 60 days
- entry |z|: 1.5, 2.0, 2.5
- exit |z|: 0.0, 0.5
That is 12 combinations. Every one goes into ledger/trials.csv, even the bad ones.
One setting is chosen using the formation period only, then used once on the
trading period.

## Costs and assumptions
- Same Indian costs as the engine: about 12 bps to buy, 10 bps to sell, per leg.
- Pairs need a short leg, which cash delivery trading does not allow. For this
  research test I assume the short leg can be traded at the same costs, with
  no borrow fee and no margin limit. This is optimistic, so a pass here is an
  upper bound, not a tradable result. Realistic shorting is Part 6.
- Equal capital to each selected pair. Trades at the close, as in the engine.

## Pass/fail rule
The strategy passes only if ALL of these hold on the trading period:
- Sharpe after costs is above the Sharpe of equal-weight buy-and-hold of the
  38 stocks over the same dates (computed at the end).
- The lower end of the 95% bootstrap interval of the Sharpe is above 0.
- Max drawdown is better than -20%.
Otherwise the verdict is NO EDGE, and I report it as the finding.

## Trial count
Every combination tried goes into ledger/trials.csv. The Deflated Sharpe Ratio
uses this count (at least 12 for this study).

## Known weaknesses, stated in advance
- The v2 download included the trading period, but nothing had been analysed
  on it when this file was committed.
- Survivorship bias, optimistic shorting, and a fixed hedge ratio.
- The data file is gitignored, so others cannot check the hash without
  downloading their own copy (see ADR 0002).