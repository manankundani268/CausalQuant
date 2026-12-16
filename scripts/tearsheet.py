import numpy as np
import pandas as pd

from causalquant.backtest import max_drawdown, portfolio_returns, sharpe
from causalquant.data.store import load_prices
from causalquant.evaluation import (
    bootstrap_sharpe_ci,
    cost_curve,
    deflated_sharpe,
    walk_forward,
)
from causalquant.signals import zscore_positions

DATA = "data/raw/prices.parquet"
LEDGER = "ledger/trials.csv"
WINDOW = 20


def make_positions(prices):
    return prices.apply(lambda col: zscore_positions(col, window=WINDOW))


def null_percentile(prices, real_gross_sharpe, n=200, seed=0):
    """Share of random +1/-1 portfolios (no costs) that the strategy beats."""
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n):
        rand = pd.DataFrame(
            rng.choice([-1.0, 1.0], size=prices.shape),
            index=prices.index,
            columns=prices.columns,
        )
        null.append(sharpe(portfolio_returns(prices, rand, buy_cost=0, sell_cost=0)))
    return (np.array(null) < real_gross_sharpe).mean() * 100


def main():
    prices = load_prices(DATA)
    positions = make_positions(prices)

    r = portfolio_returns(prices, positions)  # after costs
    gross = portfolio_returns(prices, positions, buy_cost=0, sell_cost=0)
    hold = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
    bench = portfolio_returns(prices, hold, buy_cost=0, sell_cost=0)

    s = sharpe(r)
    lo, hi = bootstrap_sharpe_ci(r)
    trials = pd.read_csv(LEDGER)
    n_trials = len(trials)
    sharpes = trials["sharpe_after_costs"].dropna()
    n_trials = len(sharpes)
    sr_std = (sharpes / np.sqrt(252)).std() if n_trials > 1 else None
    dsr = deflated_sharpe(s / np.sqrt(252), n_trials=n_trials, n_obs=len(r), sr_std=sr_std)
    pct = null_percentile(prices, sharpe(gross))

    cc = cost_curve(prices, positions)
    below = cc[cc["sharpe"] <= 0]
    breakeven = f"{below['cost_bps'].iloc[0]} bps" if len(below) else "above 100 bps"

    wf = walk_forward(prices, make_positions)

    verdict = "EDGE" if (lo > 0 and s > sharpe(bench)) else "NO EDGE"

    print("=" * 52)
    print("CausalQuant tearsheet: z-score mean reversion, 5 NSE stocks")
    print("=" * 52)
    print(f"Sharpe after costs:        {s:.3f}")
    print(f"95% bootstrap interval:    [{lo:.3f}, {hi:.3f}]")
    print(f"Max drawdown:              {max_drawdown(r):.1%}")
    print(f"Deflated Sharpe prob:      {dsr:.3f}  ({n_trials} trials)")
    print(f"Beats random (no costs):   {pct:.1f}%")
    print(f"Break-even cost:           {breakeven}")
    print(f"Walk-forward Sharpe:       {sharpe(wf):.3f}")
    print(f"Buy-and-hold Sharpe:       {sharpe(bench):.3f}")
    print("-" * 52)
    print(f"Verdict:                   {verdict}")
    print("=" * 52)


if __name__ == "__main__":
    main()
