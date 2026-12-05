# Pre-registration: z-score mean reversion, v1

**Date committed:** 2026-12-05  
**Data hash:** 4f26e373f70ebbf78a99d1ad18789697293093cf1e4158bbb1fee176f41c0e7a

## Hypothesis
Buying NSE stocks when their 20-day z-score is below -1 and selling when it
returns above 0 earns a Sharpe above the equal-weight buy-and-hold benchmark
of 0.89, after Indian delivery costs.

## Universe
5 NSE stocks: RELIANCE, HDFCBANK, ICICIBANK, INFY, SBIN.
Daily prices from 2020-01-01 to 2025-12-30.

## Development period
2020-01-01 to 2022-12-31. Settings may be adjusted using only this period.

## Test period  
2023-01-01 to 2025-12-30. Looked at once, at the end.

## Settings to try in development
- window: 10, 20, 30
- entry z-score: -0.5, -1.0, -1.5
- exit z-score: 0.0, 0.5

## Pass/fail rule
The strategy passes if the out-of-sample Sharpe (test period) is above 0.89
after costs, and the max drawdown is better than -41%.

## Trial count
Every combination tried goes into ledger/trials.csv.
The Deflated Sharpe Ratio in Part 4 uses this count.