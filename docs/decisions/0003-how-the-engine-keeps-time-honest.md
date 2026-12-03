# ADR 0003: The engine decides when trades happen, not the strategy

## The problem (Context)
A strategy looks at prices and decides how much to hold. If a strategy uses
today's return to decide, and also earns today's return, it has seen the answer
before betting. This is called look-ahead bias. It makes a strategy look great
when it is not, and it is the most common mistake in backtests.

## What I chose (Decision)
Strategies only say what position they want at the end of each day. The engine
(`src/causalquant/backtest.py`) alone decides what that position earns:

- `strategy_returns` moves every position down one day with `shift(1)`.
  A decision made on day t earns the return of day t+1.
- `net_returns` takes away the cost of every buy and every sell, using Indian
  delivery charges: about 12 bps to buy and about 10 bps to sell.
- `portfolio_returns` gives each stock an equal share of the money.
- `sharpe`, `max_drawdown`, `longest_drawdown_days`, `win_rate`,
  `profit_factor` and `turnover` judge the results.

Both functions stop with an error if the dates or the stock names do not match.
Pandas would otherwise line them up silently and give wrong numbers.

## How I know it works (the tests)
- A small hand example: a strategy that looks like a genius without the shift
  (+21%) honestly loses 10% with it.
- 200 random strategies earn about nothing before costs, and lose money after
  costs. (They use +1 and -1 so that the average exposure is zero. A 0/1 random
  strategy would just copy the stock's own uptrend.)
- Changing a decision on one day never changes a return on or before that day.
- Buy-and-hold on Reliance gives the same Sharpe (about 0.64) and drawdown
  (about -44%) that I worked out by hand in Part 1.
- A strategy that sets its position from tomorrow's return scores a Sharpe above
  10. This is a demonstration, and no honest strategy does this.

## Other choices I did not pick (Alternatives)
- **Let each strategy shift its own positions.** Easy to forget, and one mistake
  ruins the result.
- **Ignore costs at first.** Indian charges (mostly STT) are large for strategies
  that trade often, so I included them from the start.

## What gets easier and what gets harder (Consequences)
Easier:
- A strategy author cannot forget the shift, because it is not their job.
- Every result already has costs taken off.

Harder, and honestly not solved yet:
- The engine cannot catch a strategy that cheats inside its own code, for
  example by using `shift(-1)`. That is the job of the causality test in Part 3.
- The engine assumes I can trade at the close I just saw. Real trades happen at
  slightly different prices.
- Equal weights are assumed every day, but the cost of rebalancing is not charged.
- Delivery trading cannot short stocks, so positions are 0 to 1 for now.
- The flat charge of about 15 rupees for each sale (DP charge) is ignored. The
  cost rates came from broker pages that disagree on very small items.