# CausalQuant

A research project on statistical arbitrage for Indian equities. It is built to
be leakage-proof and honestly evaluated: the question is not "can I make a
backtest look good?" but "is the result real?"

## Status
v0.3: Parts 1 to 6 complete in code (data, backtest engine, signals, honest
evaluation, pairs on 38 stocks, realism checks). Pairs found no pairs under the
pre-registered rule. Next: Part 7 (real walk-forward, purged CV, v2 tag).

## Headline result
A 20-day z-score mean-reversion strategy on 5 NSE stocks does **not** have an edge.

| Measure | Value |
|---|---|
| Sharpe after Indian delivery costs | 0.185 |
| 95% bootstrap interval | [-0.574, 1.196] |
| Max drawdown | -37.7% |
| Equal-weight buy-and-hold Sharpe | 0.888 |
| Break-even cost | about 30 bps (my costs are about 10 to 12 bps per trade) |
| Verdict | NO EDGE |

The pre-registered success rule was a Sharpe above buy-and-hold after costs.
The strategy missed it, and the interval includes zero. I report that as the finding.

## Part 5 result: pairs trading on 38 NSE stocks (v2)

On 2026-12-17 I ran the pre-registered pipeline once
(`scripts/run_pairs_v2.py`, `preregistration_v2.md`).

- Formation period 2020-01-01 to 2022-12-31.
- 703 pairs tested with Engle-Granger cointegration.
- Benjamini-Hochberg at q = 0.05 selected **0 pairs**.
- Under the pre-registered rule, no pair reached the trading period, so no
  trading-period test was run and no pairs Sharpe is reported.
- **Verdict: NO PAIRS.** The pairs strategy is not supported by this data.

I ran the script twice. Both runs gave the same result. The second run was
a second look at the same data, so I treat the look as spent. The pre-registration
asked for one look, and I did not change any setting after seeing the output.

Why this result is plausible: at a 5% threshold, about 35 of 703 pairs would pass
by luck alone. BH removed all of them, which is the correction doing its job. It
also means the five-stock result is not a fair test of pairs trading in general. The
38-stock universe is larger but still drawn from today's large companies (survivorship bias).

The pairs selection run has no trading-period Sharpe, so it is excluded from the trial count in tearsheet.py. The ledger also holds three Part 6 rows (a forced pair), so the v1 Deflated Sharpe now uses 4 trials. Those trials are a different strategy, so that DSR is not a clean multiple-testing correction of the z-score result.

## Part 6: realism checks (single run, 2023-2025)
Forced pair HDFCBANK/ICICIBANK (not a finding; Part 5 selected no pairs).
| Check | Result |
|---|---|
| Net Sharpe, borrow 0.5%/yr (placeholder) | 0.290 (gross 0.573) |
| H1: borrow cuts Sharpe by more than 0.1 | Fails (0.019) |
| H2: event-driven vs vectorized engine | Holds (gap 0) |
| H3: circuit days above 0 (20% band, placeholder) | Fails (0 days) |
| One-day fill delay | 0.204 |
Costs, not borrow, take most of the Sharpe. The circuit count is a lower bound
(close-to-close data only). The pre-registered decisions were committed before the run.

## Leakage museum
Four common ways a signal can use the future, measured on 50 random zero-drift
price paths (so any profit is fake):

| Signal | Honest Sharpe | Leaky Sharpe |
|---|---|---|
| Centered z-score | 0.03 | 3.94 |
| filtfilt smoother | 0.00 | 4.48 |
| Kalman smoother | 0.00 | 4.44 |
| Whole-history average | 0.03 | 0.22 |

A causality test (cut off the future and check the past does not change) catches
all four.

## How it works
- `data/`: download, validate, freeze prices as parquet with a SHA-256 hash.
- `backtest.py`: a decision made at the close of day t earns the return of day t+1
  (enforced inside the engine). Costs are Indian delivery charges: about 12 bps to
  buy and 10 bps to sell. Metrics include Sharpe and max drawdown.
- `signals.py`: rolling z-score, 1D Kalman filter, half-life of mean reversion.
- `evaluation.py`: bootstrap interval, Deflated Sharpe Ratio, walk-forward,
  random-strategy null model, cost curve.
- `scripts/tearsheet.py`: prints all results on one page.

## Setup
```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Run
```
python scripts/freeze.py        # download, validate, save, write data_manifest.yaml
python scripts/verify_data.py   # check the data file still matches its hash
python scripts/tearsheet.py     # print the results above
pytest                          # 93 tests
```

## Limitations (please read)
- **5 stocks, chosen today.** They are large, successful companies, so the
  results have survivorship bias.
- **The pre-registered test was not clean.** The protocol said to look at the
  test period once. I ran the full period during development, so none of these
  numbers is a clean out-of-sample test.
- **Walk-forward is weak.** The strategy has nothing fitted on the training
  window, so the walk-forward result (0.72) only drops the first period, which
  includes the 2020 crash. It is not evidence of an edge.
- **The Deflated Sharpe has one trial.** With a single attempt in the trial
  ledger it equals the probability that the Sharpe is above zero. It becomes a
  real correction as more settings are tried.
- **The random baseline is not a perfect match.** Random strategies use +1 and -1,
  while the strategy is long-only, so part of "beats 82% of random" is the stocks'
  uptrend.
- Long-only (no shorting in delivery trading), trades at the close, no
  rebalancing costs, a flat DP charge ignored, and prices come from Yahoo Finance,
  which can be revised.
- **The pairs result rests on one run on the 38-stock universe.** It is a
  pre-registered null result, not proof that no pair in the Indian market is
  cointegrated. Shorting is also not modelled yet (delivery trading cannot short),
  so even a selected pair could not be traded as tested.