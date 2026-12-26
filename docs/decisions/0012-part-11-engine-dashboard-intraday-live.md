# ADR 0012: A faster engine, a dashboard, an intraday check and a live pipeline

## The problem (Context)
The null model and any grid of strategies need thousands of backtests, and the pandas
loop is slow. I also wanted the results visible on one page, a check of whether free
intraday data can support a test, and a way to run one frozen signal daily without
touching research data.

## What I chose (Decision)
Everything about the speed-up was fixed in `docs/protocol/preregistration_v8.md` before
any timing.

| Piece | What it does, in simple words |
|---|---|
| `backtest_batch.py` | Runs thousands of strategies at once as one array, with the same rules as `net_returns` (shift by one day, same costs). NumPy and torch versions. |
| Agreement gate | The benchmark refuses to time anything unless the batched engine matches pandas to 1e-12. |
| `bench_engine.py` | Warm-up, then the median of 5 repeats, GPU calls synchronised, every row printed. |
| `reporting.py`, `dashboard/app.py` | A Streamlit page that reads the ledger and the saved verdict lines. It shows NO EDGE unless a run says PASS. |
| `freeze_intraday.py` | Measures how much intraday history exists and freezes it with a hash. Its end date is fixed at 2025-12-31, so no 2026 prices are touched. |
| `daily_signal.py`, `paper.py`, `paper_trade.py`, `daily.yml` | A scheduled job and a simulated broker for the frozen z-score rule. It refuses to run before 2027-01-02 and writes only to its own branch. |

## The result
All numbers use synthetic prices of the project's shape. Baseline is NumPy batch unless stated.
- Laptop CPU: NumPy batch is 62 to 248x faster than the pandas loop; torch CPU is 2.7x faster than NumPy at 1000 strategies.
- Colab T4: at 1000 strategies the GPU is 38x faster than NumPy (float32, compute only) and 10.7x with transfer; at 10000, 77x and 17.8x. At 1 to 10 strategies the GPU is 3.5 to 5.6x slower.
- The batched null model reproduced the tearsheet percentile (82.5).
- Intraday: hourly history gave 358 days, below the 365-day rule, so no strategy test was run. The 5-minute data lies only in 2026, which stays untouched until the holdout.

## Other choices I did not pick (Alternatives)
- **Compare only against pandas.** The pandas loop is slow, so the gain looks inflated.
- **Mix laptop and Colab numbers in one table.** The machines and library versions differ.
- **A DSR chart on the dashboard.** I did not rebuild the DSR logic outside the tearsheet.
- **Paper trading through a broker API.** I did not verify any Indian broker offers one.

## What gets easier and what gets harder (Consequences)
Easier:
- Any grid or null model can run at thousands of strategies in seconds.
- The results are visible on one page.

Harder, and not solved yet:
- Speed-ups are hardware and version specific, from synthetic data, on a free-tier GPU.
- The CPU null-model gain is modest, and I think random-number generation dominates (unmeasured).
- Laptop NumPy slows by 39x from 100 to 1000 strategies, and I have not found out why.
- The GPU null model uses a different random stream, so it is timing only.
- The daily job and paper broker have unit-tested logic only. The workflow's first real run is after 2027-01-02.
- Paper trading is a pipeline test. No strategy here has an edge, and a few weeks gives a meaningless Sharpe.
- The paper broker uses fixed slots and whole shares, unlike the backtest.
- The intraday delivery-cost model would not apply to real intraday trading.