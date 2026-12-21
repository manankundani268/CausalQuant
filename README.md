# CausalQuant

A research project on statistical arbitrage for Indian equities. It is built to
be leakage-proof and honestly evaluated: the question is not "can I make a
backtest look good?" but "is the result real?"

## Status
v0.6: Parts 1 to 9 complete. Next: regimes and conformal prediction.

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

The pairs selection run has no trading-period Sharpe, so it is excluded from the trial count in tearsheet.py. The ledger now counts 27 trials: the v1 row, three Part 6 rows (a forced pair), 18 Part 7 grid rows, one overlay row, two Part 8 rows and two Part 9 rows. These include other strategies, so the v1 Deflated Sharpe (0.199) is a penalty for how much I tried, not a clean multiple-testing correction of the z-score result.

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

## Part 7: fit on the past, test on the next block
Pre-registered in `docs/protocol/preregistration_v4.md` before any run. 18 settings
(windows 10/20/30, entries -0.5/-1.0/-1.5, exits 0.0/0.5), development period
2020-2022 only, 6 blocks, expanding walk-forward, purged k-fold, PBO.

| Measure | Value |
|---|---|
| Walk-forward Sharpe after costs (622 days) | 0.635 |
| 95% bootstrap interval | [-0.369, 1.656] |
| Buy-and-hold Sharpe, same days | 1.709 |
| PBO | 0.529 |
| Deflated Sharpe of the v1 z-score result (23 trials, at the time) | 0.394 |
| Verdict | NO EDGE |

All three pass rules failed. The five folds chose four different settings. The
benchmark is high because the stitched days skip the 2020 crash and cover a
recovery, so 1.709 is not comparable to the 0.888 in v1. A risk overlay (vol
targeting, drawdown stop) gave Sharpe 0.495 and was reported as descriptive only.

The tearsheet's walk-forward Sharpe of 0.720 comes from the older walk-forward, which
fits nothing. The Part 7 number (0.635) is the one with fitting. The 18 ledger rows
and the overlay row were written by the run script, not by hand (changes ADR 0004).

## Part 8: a boosting model under the same rules
Pre-registered in `docs/protocol/preregistration_v5.md` before any ML code. 38 stocks,
5 causal features, triple-barrier labels, purged walk-forward, one fixed model.

| Measure | Value |
|---|---|
| Arm A Sharpe after costs (623 days) | 1.061 |
| 95% bootstrap interval | [-0.146, 2.378] |
| Buy-and-hold Sharpe, same days | 2.009 |
| Shuffled-label Sharpe: mean / 95th pct / max | 0.406 / 1.029 / 1.520 |
| Deflated Sharpe of the v1 z-score result (25 trials, at the time) | 0.239 |
| Verdict | NO EDGE |

Only the shuffled-label rule passed, by 0.03, and one shuffled run (max 1.520) beat the
real model. The shuffled runs average 0.406 because a long-only book earns market
drift, so the floor for "no signal" is not zero. The meta-label arm (descriptive)
scored 0.118 and the plain z-score rule 0.972 on the same days.

## Part 9: LSTM and TCN under the same rules
Pre-registered in `docs/protocol/preregistration_v6.md` before any net code. 38 stocks,
the last 20 days of return and volatility as input, the same labels, purged folds and
trading rule as Part 8, 5 seeds per net (median reported), 20 shuffled-label runs per net.
Buy-and-hold Sharpe on the same 623 days: 2.009. Boosting re-run: 1.061.

| Measure | LSTM | TCN |
|---|---|---|
| Median-seed Sharpe after costs | 0.666 | -0.239 |
| Seed Sharpes (range) | -0.133 to 0.998 | -0.308 to 0.351 |
| 95% bootstrap interval | [-0.583, 1.885] | [-1.000, 0.518] |
| Shuffled-label Sharpe: mean / 95th pct / max | -0.140 / 0.003 / 0.062 | -0.232 / 0.400 / 0.787 |
| Exposure: stock-days / days with a position | 17.5% / 90.7% | 9.7% / 79.1% |
| Verdict | NO EDGE | NO EDGE |

Deflated Sharpe of the v1 z-score result (27 trials): 0.199.

The LSTM passed only the shuffled-label rule; the TCN failed all three. Seed results
vary widely, so a single seed could tell almost any story. The boosting model holds
15.5% of stock-days and has a position on 90.7% of days, so these books are thinly invested.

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
- `pairs.py`, `realism.py`, `engine_events.py`: pair trading with costs and borrow, circuit
  and fill-delay checks, and an independent day-by-day engine used as a cross-check.
- `evaluation.py` also has `grid_returns`, `walk_forward_fit`, `purged_kfold_picks`, `pbo`.
- `backtest.py` also has `risk_overlay` (vol targeting, drawdown stop; past returns only).
- `scripts/run_walkforward_v4.py`: the one real Part 7 run (refuses to run twice).
- `features.py`: 5 causal features and triple-barrier labels (with an end date per label).
- `evaluation.py` also has `purged_train_index` and `ml_walk_forward` (fixed boosting
  model, purged expanding folds, optional shuffled-label control).
- `scripts/run_ml_v5.py`: the one real Part 8 run (refuses to run twice).
- `features.py` also has `make_windows` (causal 20-day windows). `models.py`: LSTM, TCN
  (left-padded) and one fixed training recipe. `evaluation.py` also has `seq_walk_forward`
  and `exposure`. `scripts/run_seq_v6.py`: the one real Part 9 run (refuses to run twice).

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
pytest                          # 142 tests
```

## Limitations (please read)
- **5 stocks, chosen today.** They are large, successful companies, so the
  results have survivorship bias.
- **The pre-registered test was not clean.** The protocol said to look at the
  test period once. I ran the full period during development, so none of these
  numbers is a clean out-of-sample test.
- **The v1 walk-forward is weak (Part 7 adds a fitted one).** The v1 strategy has
  nothing fitted on the training window, so its walk-forward result (0.72) only drops
  the first period, which includes the 2020 crash. It is not evidence of an edge.
- **The Deflated Sharpe is only roughly corrected.** It counts 27 ledger trials, but
  they span different strategies and settings, so treat 0.199 as a penalty, not an exact figure.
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
- **PBO 0.529 is close to the line.** With 70 overlapping splits it means "no evidence
  that picking the best setting helps", not "proven overfit".
- **The grid was chosen after v1.** Even 18 settings carry my earlier knowledge.
- **About 620 test days.** The Sharpe standard error is near 0.6, so this test cannot
  prove an edge.
- **The overlay ignores resizing costs** and the overlay row counts as a trial, so the
  Deflated Sharpe is still not a clean correction.
- **2023-2025 has been seen.** The z-score strategy ran on it in v1, and the Part 6
  forced pair ran on it too. Parts 7 to 9 never touched it, but it is not a clean
  holdout for any strategy I have built so far.
- **Exposure of the shuffled controls is not printed.** The real boosting model holds
  15.5% of stock-days (measured in Part 9). I cannot say how much of Part 8's shuffled
  0.406 is market drift. The nets' negative shuffled means probably come from near-idle
  books paying costs, but I did not measure that.
- **50 shuffled runs (Part 8) and 20 per net (Part 9) are coarse tests.** In Part 8, at
  least one shuffled run beat the real model.
- **38 stocks move together.** The effective sample is far smaller than about 28,000 rows.
- **The Part 8 and Part 9 model settings are my choice**, made after seeing earlier parts,
  and were not tuned.
- **The Part 9 shuffled control is not like-for-like with Part 8.** Rule 3 means a different
  thing for nets, so the LSTM's pass on it is weak evidence.
- **Seed spread is large.** Five seeds is coarse, and I report the median, not the best.
- **The TCN sees 15 days and the LSTM 20.** I cannot separate architecture from window.
- **Two architectures were tested.** A pass would have been a hint to replicate, not a finding.