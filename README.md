# CausalQuant

A research project on statistical arbitrage for Indian equities. It is built to
be leakage-proof and honestly evaluated: the question is not "can I make a
backtest look good?" but "is the result real?"

## Status
v0.9.1: Parts 1 to 12 built; the 2026 holdout is spent. Next: the write-up and the first live run of the daily job.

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
The clean 2026 forward holdout (Part 12) found no edge in any strategy I built.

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

The pairs selection run has no trading-period Sharpe, so it is excluded from the trial count in tearsheet.py. The ledger now counts 35 trials: the v1 row, three Part 6 rows (a forced pair), 18 Part 7 grid rows, one overlay row, two Part 8 rows, two Part 9 rows, three Part 10 rows and five Part 12 rows. These include other strategies, so the v1 Deflated Sharpe (0.000 at 35 trials, 0.140 at 30) is a penalty for how much I tried, not a clean multiple-testing correction of the z-score result.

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

Deflated Sharpe of the v1 z-score result (27 trials, at the time): 0.199.

The LSTM passed only the shuffled-label rule; the TCN failed all three. Seed results
vary widely, so a single seed could tell almost any story. The boosting model holds
15.5% of stock-days and has a position on 90.7% of days, so these books are thinly invested.

## Part 10: conformal prediction and a regime filter
Pre-registered in `docs/protocol/preregistration_v7.md` before any code. The Part 8
boosting model, but a stock is held only if a 90% class-conditional conformal prediction
set is exactly {1}. 38 stocks, same labels, purged folds and costs. Buy-and-hold Sharpe on
the same 623 days: 2.009.

| Arm | Sharpe | Exposure (stock-days) |
|---|---|---|
| A: Part 8 model (re-run) | 1.061 | 15.5% |
| B: fit on 75% of rows, v5 rule (control) | -0.114 | 16.2% |
| C: conformal (verdict) | 0.515 | 8.8% |
| D: A, flat on stressed days | 1.000 | 15.3% |

| Measure | Arm C |
|---|---|
| 95% bootstrap interval | [-0.787, 2.014] |
| Shuffled-label Sharpe: mean / 95th pct / max | -0.080 / 0.568 / 1.191 |
| Shuffled mean exposure | 10.3% |
| Stitched coverage, class 0 / class 1 | 0.915 / 0.900 |
| Deflated Sharpe of the v1 z-score result (30 trials, at the time) | 0.140 |
| Verdict | NO EDGE |

All three pass rules failed (rule 3 by 0.05). Coverage held in aggregate but varied by
fold (0.808 to 0.971). The stressed regime was only 42 of 623 days (6.7%), because the
threshold includes the 2020 crash, so the calm and stressed Sharpes are descriptive.
Fitting on 75% of the rows moved the Part 8 model from 1.061 to -0.114, so the Part 8
number is one draw, not a stable result.

## Part 11: faster engine, dashboard, intraday check, live pipeline
The speed-up was pre-registered in `docs/protocol/preregistration_v8.md` before any timing.
All timings use synthetic prices (747 days x 38 stocks), the median of 5 repeats, and
ran only after the batched engine matched the pandas engine to 1e-12 (an agreement gate).
No strategy result and no ledger row comes from this part.

Laptop (AMD CPU, Python 3.12, numpy 2.5.5, pandas 3.1.1, torch 2.16.0 CPU), milliseconds:

| Strategies | pandas loop | NumPy batch | torch CPU |
|---|---|---|---|
| 1 | 2.66 | 0.08 | 0.16 |
| 100 | 193.10 | 0.78 | 0.95 |
| 1000 | 1869.32 | 30.20 | 11.01 |
| 10000 | not run | 340.62 | 208.68 |

Colab (Tesla T4, Python 3.13, numpy 2.4.6, pandas 2.2.3, torch 2.14.1 with CUDA 13), milliseconds:

| Strategies | pandas loop | NumPy batch | GPU f64 | GPU f32 | GPU f32 + transfer |
|---|---|---|---|---|---|
| 1 | 2.76 | 0.08 | 0.44 | 0.47 | 0.55 |
| 100 | 274.61 | 1.93 | 0.88 | 0.65 | 1.11 |
| 1000 | 2754.64 | 18.68 | 1.37 | 0.49 | 1.75 |
| 10000 | not run | 292.38 | 10.75 | 3.78 | 16.46 |

At 1 to 10 strategies the GPU is slower than NumPy. At 1000 strategies it is about 38x
faster than NumPy (float32, compute only) and about 10.7x faster with host-to-device
transfer. NumPy batch is 62x to 248x faster than the pandas loop on the laptop. The
random-book null model gains less on CPU (about 2.6x to 3.1x over the pandas loop), and
the batched null model reproduced the tearsheet percentile (82.5). Laptop and Colab
numbers come from different machines and library versions, so they are not comparable.

- **Dashboard:** `pip install -e ".[dashboard]"`, then `streamlit run dashboard/app.py`.
  It shows NO EDGE unless a saved run reports PASS.
- **Intraday check:** free hourly history gave 358 days for 3 stocks, below my
  pre-registered 365-day rule, so no intraday strategy test was run. Free 5-minute data
  exists only inside 2026, which stayed untouched until the holdout.
- **Live pipeline:** `daily_signal.py` and a simulated broker are built for the frozen
  z-score rule. They refuse to run before 2027-01-02, and their first real run is still
  pending. Paper trading is a pipeline test, not a performance claim.

## Part 12: the 2026 forward holdout
Pre-registered in `docs/protocol/preregistration_v9.md` before any 2026 price was
downloaded. Five frozen strategies, fitted once on prices to 2025-12-30 and never retrained,
tested once on **245 return days** of 2026 with the same costs and pass rules.

The pre-registered window ended on 2026-12-31, but that day has no prices in the frozen
file (all 38 cells are empty), so it was not evaluated. This deviates from the
pre-registration. The 2026 file was downloaded once, frozen and hashed
(`manifests/prices_holdout_2026.yaml`), and the run script checked the hashes and refused
to run twice. Benchmark Sharpe (buy-and-hold, same days): 0.091. Prediction recorded before
the run: NO EDGE for all five.

| Strategy | Sharpe | 95% interval | Exposure (stock-days / days) | Verdict |
|---|---|---|---|---|
| Z-score (20, -1.0, 0.0) | -0.395 | [-2.109, 1.847] | 42.1% / 97.6% | NO EDGE |
| Boosting (Part 8) | -3.458 | [-4.921, -1.104] | 5.0% / 75.3% | NO EDGE |
| Conformal (Part 10) | -2.473 | [-4.181, -0.493] | 5.8% / 72.1% | NO EDGE |
| LSTM (median of 5 seeds) | -1.706 | [-3.836, 1.003] | 1.2% / 23.5% | NO EDGE |
| TCN (median of 5 seeds) | -1.497 | [-2.918, 0.167] | 5.9% / 77.3% | NO EDGE |

| Shuffled-label control | Mean / 95th pct / max | Mean exposure (stock-days) |
|---|---|---|
| Boosting (50 runs) | -0.649 / 0.968 / 1.197 | 0.4% |
| Conformal (50 runs) | -1.580 / -0.499 / -0.329 | 10.5% |
| LSTM (20 runs) | 0.000 / 0.000 / 0.000 | 0.0% |
| TCN (20 runs) | 0.041 / 0.572 / 1.362 | 0.0% |

Deflated Sharpe of the v1 z-score result (35 trials): 0.000. This is driven by the five
very negative holdout Sharpes widening the spread across ledger rows, so it is not new
evidence about the z-score result. At 30 trials it was 0.140.

None of the five beat buy-and-hold, and the boosting and conformal intervals lie entirely
below zero. Every LSTM and TCN seed was negative (LSTM -2.142 to -1.301, TCN -1.778 to
-0.399). The shuffled controls for boosting, the LSTM and the TCN were nearly idle, so the
third pass rule mostly meant "beat doing nothing" for those three. The LSTM held about
half a stock on average, so its Sharpe rests on very few trades. I did not measure why
boosting and conformal lost money in 2026. The holdout is spent: no tuning and no retry.

### Mutation check and reproducibility
`scripts/mutation_check.py` breaks the code in 12 ways (for example removing a shift or
the purge) and checks that a test fails. One run killed 10 of 12: **two leakage defences
(the purge, and the walk-forward fit training into the test block) had no test protecting
them.** The real code was correct, but nothing would have caught a regression. After adding
tests for both, the final run killed 12 of 12. This shows those 12 breakages are caught,
not that the code is leak-free.

`python scripts/reproduce.py --fresh` confirms that both frozen data files match their
hashes and that a new download differs by at most 6.6e-07 relative on any price (the
tolerance is 1e-6). The 38-stock download needed the loader's retry for 8 tickers on its
first pass. Fresh downloads drift, so only the frozen files are exactly reproducible.

### Reality Check
`docs/protocol/preregistration_v10.md` fixed White's Reality Check before the run. Two
families, each asking whether the best strategy beats equal-weight buy-and-hold after
costs, with a block bootstrap:

| Family | Days | Best strategy | Mean excess | p-value | Verdict |
|---|---|---|---|---|---|
| 18 z-score settings, 5 stocks | 746 | z30_-1.5_0.5 | -7.84 bps/day | 1.000 | cannot reject |
| Part 8 to 10 strategies, 38 stocks | 623 | z-score (20, -1.0, 0.0) | -9.32 bps/day | 0.999 | cannot reject |

Every strategy had a negative average excess return, so there was no edge to find. This
says little about timing skill: the books are long-only and partly invested, and the
benchmark is fully invested in a rising market with no costs. **The pre-registration and
the output were committed together after the run (commit 5dc3a74), so the history does not
prove the pre-registration came first.** The Part 9 nets are not included.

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
- `evaluation.py` also has `conformal_sets`, `fit_cal_masks`, `conformal_walk_forward`,
  `regime_sharpes`, `flat_when_stressed`. `signals.py` also has `market_vol` and
  `stressed_flags`. `scripts/run_regime_conformal_v7.py`: the one real Part 10 run
  (refuses to run twice).
- `backtest_batch.py`: NumPy and torch engine that runs thousands of strategies at once.
  `reporting.py` and `dashboard/app.py`: a read-only results page. `paper.py`: a simulated
  broker. `scripts/bench_engine.py`, `freeze_intraday.py`, `daily_signal.py`, `paper_trade.py`.
- `config.py` also has `all_tickers` (flattens sector-grouped ticker lists).
  `reproduce.py`: manifest hash checks, a drift report against a fresh download, and the
  price join for the holdout. `evaluation.py` also has `holdout_positions` (fit once, no
  retraining) and `reality_check`. `scripts/freeze_holdout.py` and `scripts/run_holdout_v9.py`:
  the 2026 holdout (refuse to run before 2027-01-01 and to run twice).
  `scripts/reproduce.py`, `scripts/mutation_check.py`, `scripts/run_reality_check_v10.py`.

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
pytest                          # 205 tests
python scripts/reproduce.py     # check data hashes (add --fresh to compare a new download)
python scripts/mutation_check.py   # break the code on purpose, check tests notice (writes once)
python scripts/bench_engine.py --label laptop-cpu   # engine benchmark (writes once)
streamlit run dashboard/app.py  # results page (needs: pip install -e ".[dashboard]")
```

## Limitations (please read)
- **5 stocks, chosen today.** They are large, successful companies, so the
  results have survivorship bias.
- **The pre-registered test was not clean.** The protocol said to look at the
  test period once. I ran the full period during development, so none of the
  development-period numbers is a clean out-of-sample test. Only the 2026 holdout is.
- **The v1 walk-forward is weak (Part 7 adds a fitted one).** The v1 strategy has
  nothing fitted on the training window, so its walk-forward result (0.72) only drops
  the first period, which includes the 2020 crash. It is not evidence of an edge.
- **The Deflated Sharpe mixes strategies and periods.** It counts 35 ledger trials, and
  after the holdout it rounds to 0.000 (0.140 at 30 trials), so read it as a penalty,
  not as a probability.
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
- **About 620 development test days.** The Sharpe standard error is near 0.6, so those
  tests cannot prove an edge.
- **The overlay ignores resizing costs** and the overlay row counts as a trial, so the
  Deflated Sharpe is still not a clean correction.
- **2023-2025 has been seen.** The z-score strategy ran on it in v1, and the Part 6
  forced pair ran on it too. Parts 7 to 11 never touched it, but it is not a clean
  holdout for any strategy I built before Part 12. 2026 was a clean holdout, used once.
- **Exposure of the Part 8 and Part 9 shuffled controls is not printed.** Parts 10 and 12
  print it, so only those controls are like-for-like. I cannot say how much of Part 8's
  shuffled 0.406 is market drift. The nets' negative shuffled means probably come from
  near-idle books paying costs, but I did not measure that.
- **50 shuffled runs (Parts 8, 10 and 12) and 20 per net (Parts 9 and 12) are coarse tests.**
  In Part 8, at least one shuffled run beat the real model.
- **38 stocks move together.** The effective sample is far smaller than about 28,000 rows.
- **The Part 8, 9 and 10 model settings are my choice**, made after seeing earlier parts,
  and were not tuned.
- **The Part 9 shuffled control is not like-for-like with Part 8.** Rule 3 means a different
  thing for nets, so the LSTM's pass on it is weak evidence.
- **Seed spread is large.** Five seeds is coarse, and I report the median, not the best.
- **The TCN sees 15 days and the LSTM 20.** I cannot separate architecture from window.
- **Two architectures were tested.** A pass would have been a hint to replicate, not a finding.
- **The Part 8 Sharpe of 1.061 is fragile.** Fitting on 75% of the rows gave -0.114, so
  treat it as one draw.
- **Conformal coverage is an aggregate, not a guarantee.** It assumes exchangeable rows,
  and per-fold coverage ranged from 0.808 to 0.971.
- **Only 42 stressed days.** The regime split is descriptive, and the threshold is
  dominated by the 2020 crash.
- **One run, no repeats.** The conformal-over-control gain of +0.63 (Arm C against Arm B)
  is within noise.
- **Speed-ups are hardware and version specific.** They come from synthetic data, one laptop
  and a free-tier Colab GPU.
- **The CPU null-model gain is modest** (about 2.6x to 3.1x over the pandas loop). I think
  random-number generation dominates, but I did not measure that.
- **The GPU null model uses its own random stream,** so it is timing only.
- **The live job and the paper broker have not run yet.** Only their logic is unit-tested.
- **Paper trading is a pipeline test.** No strategy here has an edge.
- **The 2026 holdout is one look at 245 days.** The Sharpe standard error is near 1.0, so
  it can fail to reject an edge but cannot prove one.
- **The last day of the holdout (2026-12-31) is missing.** The frozen file has an empty row
  for it, for a reason I did not investigate, so the run used 245 return days, not the 246
  pre-registered. It hit every strategy and the benchmark equally, and I did not refreeze.
- **Five strategies were tested on one year.** The two intervals below zero are not
  corrected for five looks, and conformal is a variant of boosting.
- **The Part 12 shuffled controls were nearly idle** for boosting, the LSTM and the TCN,
  and the LSTM's own exposure was 1.2% of stock-days, so its Sharpe rests on very few trades.
- **The holdout is spent.** No tuning or retry on 2026 is allowed, and the 38 tickers were
  chosen in 2026 from surviving companies, so survivorship bias remains.
- **The mutation check covers 12 breakages I chose,** and I wrote both the code and the
  tests. It does not prove the code is leak-free.
- **Yahoo prices drift by up to about 7e-07 relative** between downloads, so only the
  frozen files reproduce exactly.
- **The Reality Check was committed after it ran.** The pre-registration and its output
  share one commit, so the order is not provable from git.
- **The Reality Check is mostly an exposure result.** Long-only, partly invested books
  trail a fully invested benchmark in a rising market, and the benchmark has no costs.