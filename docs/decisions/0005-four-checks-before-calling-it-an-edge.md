# ADR 0005: A strategy must pass four honest checks before I call it an edge

## The problem (Context)
A backtest can show a good Sharpe ratio by luck. My strategy earns money on paper,
but paper results lie in three ways:
1. A Sharpe is computed from noisy daily returns, so it has uncertainty.
2. If I try many settings and report the best, I am reporting luck.
3. Trading costs can eat a small edge.

If I only look at one number, I can fool myself.

## What I chose (Decision)
Four checks, each in `src/causalquant/evaluation.py`, and one page that prints all of them (`scripts/tearsheet.py`).

| Check | Question it answers | How it works |
|---|---|---|
| Bootstrap interval | How sure am I about the Sharpe? | Resample blocks of 20 days many times and look at the spread of Sharpes. |
| Deflated Sharpe | After the number of things I tried, could this be luck? | Counts the rows in `ledger/trials.csv`. |
| Null model | Does the strategy beat random guessing? | Run many random +1/-1 strategies and find the rank. |
| Cost curve | How fragile is the result? | Re-run at 0 to 100 bps and find where the Sharpe reaches zero. |

The verdict rule was written before I looked: **EDGE** only if the lower end of the
interval is above zero and the Sharpe beats equal-weight buy-and-hold.
Otherwise **NO EDGE**.

## The result
Sharpe after costs 0.185, interval [-0.574, 1.196], buy-and-hold 0.888.
Verdict: **NO EDGE**. The interval includes zero, and buy-and-hold is far better.
The cost curve reaches zero at about 30 bps, so costs are not what kills it;
the signal is simply weak.

## Other choices I did not pick (Alternatives)
- **Report only the Sharpe.** Looks simple, and hides how uncertain it is.
- **Tune until the numbers look good.** This is the mistake the project is built to avoid.
- **A full walk-forward with fitting.** Right idea, but my strategy has no fitted
  settings yet, so it is postponed to Part 7.

## What gets easier and what gets harder (Consequences)
Easier:
- A reviewer sees every honest check on one page.
- A bad result is reported as bad, with evidence.
- When I try new strategies, they go through the same four checks.

Harder, and not solved yet:
- With one row in the ledger, the Deflated Sharpe does not correct anything.
  I must add a row for every setting I try, or it will be too optimistic.
- The pre-registered test period was seen during development, so my numbers are
  not clean out-of-sample results. I say so in the README.
- The walk-forward number is not real out-of-sample evidence yet.
- The random baseline is +1/-1 while the strategy is long-only, so the percentile
  is slightly favourable to the strategy.