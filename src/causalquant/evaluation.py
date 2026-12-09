import numpy as np
import pandas as pd
from scipy.stats import norm

from causalquant.backtest import net_returns, portfolio_returns, sharpe, strategy_returns


def bootstrap_sharpe_ci(returns, n=1000, block=20):
    # 1. Drop NaN values and convert to a 1D numpy array
    clean_returns = pd.Series(returns).dropna().to_numpy()
    target_days = len(clean_returns)

    if target_days < block:
        raise ValueError("Not enough data points for the given block size.")

    rng = np.random.default_rng(seed=42)
    max_start = target_days - block
    sharpes = []

    # 2. Repeat n times
    for _ in range(n):
        # a. Build a resampled series by picking random blocks until we have enough days
        blocks = []
        current_days = 0

        while current_days < target_days:
            start_idx = rng.integers(0, max_start + 1)
            blocks.append(clean_returns[start_idx : start_idx + block])
            current_days += block

        resampled = np.concatenate(blocks)[:target_days]

        # b. Compute the Sharpe of that resampled series (assuming 0 risk-free rate)
        std = np.std(resampled, ddof=1)
        if std == 0:
            continue
        else:
            sharpe = np.mean(resampled) / std * np.sqrt(252)

        # c. Store the Sharpe
        sharpes.append(sharpe)

    # 3. Return the 2.5th and 97.5th percentiles of the stored Sharpes
    ci_lower, ci_upper = np.percentile(sharpes, [2.5, 97.5])
    return ci_lower, ci_upper


def deflated_sharpe(sharpe_obs, n_trials, n_obs, skew=0.0, kurt=3.0, sr_std=None):
    """Probability that a per-day Sharpe is real after n_trials attempts.

    sharpe_obs and sr_std are per-day (annual Sharpe / sqrt(252)).
    sr_std is the spread of Sharpes across your trials.
    """
    sigma_sr = np.sqrt((1 - skew * sharpe_obs + ((kurt - 1) / 4) * sharpe_obs**2) / (n_obs - 1))
    if n_trials < 2:  # one attempt: nothing to correct for
        return float(norm.cdf(sharpe_obs / sigma_sr))
    if sr_std is None:
        sr_std = sigma_sr  # rough fallback when the trial Sharpes are unknown
    expected_max = sr_std * (
        (1 - np.euler_gamma) * norm.ppf(1 - 1 / n_trials)
        + np.euler_gamma * norm.ppf(1 - 1 / (n_trials * np.e))
    )
    return float(norm.cdf((sharpe_obs - expected_max) / sigma_sr))


def walk_forward(prices, positions_fn, n_splits=5):
    n = len(prices)
    split_size = n // (n_splits + 1)
    oos = []
    for i in range(n_splits):
        start = split_size * (i + 1)
        test_prices = prices.iloc[start : start + split_size]
        positions = positions_fn(test_prices)
        if isinstance(test_prices, pd.DataFrame):
            r = portfolio_returns(test_prices, positions)
        else:
            r = net_returns(test_prices, positions)
        oos.append(r)
    return pd.concat(oos)


def null_model_sharpe(prices, positions_fn, n=500, seed=0):
    rng = np.random.default_rng(seed)  # keep the generator
    p = prices.iloc[:, 0] if isinstance(prices, pd.DataFrame) else prices
    rand_pos = rng.choice([-1.0, 1.0], len(p))  # use it here
    pos = positions_fn(p)
    returns = strategy_returns(p, pos)
    # 1. real strategy Sharpe
    real_sharpe = sharpe(returns)

    # 2. random ±1 Sharpe n times
    null_sharpes = []
    for _ in range(n):
        rand_pos = np.random.choice([-1, 1], len(p))
        s = sharpe(strategy_returns(p, pd.Series(rand_pos, index=p.index)))
        null_sharpes.append(s)

    null_sharpes = np.array(null_sharpes)

    # 3. percentile
    percentile = (null_sharpes < real_sharpe).mean() * 100

    # 4. return
    return null_sharpes, real_sharpe, percentile


def cost_curve(prices, positions, costs=None):
    if costs is None:
        costs = [0, 5, 10, 15, 20, 30, 50, 75, 100]
    rows = []
    for bps in costs:
        c = bps / 10000  # convert bps to fraction
        # compute net returns at this cost level
        if isinstance(positions, pd.Series):
            returns = net_returns(prices, positions, c, c)
        else:
            returns = portfolio_returns(prices, positions, c, c)
        # compute Sharpe
        sharpe_value = sharpe(returns)
        # append {"cost_bps": bps, "sharpe": sharpe_value}
        rows.append({"cost_bps": bps, "sharpe": sharpe_value})
    return pd.DataFrame(rows)
