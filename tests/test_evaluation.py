import numpy as np
import pandas as pd

from causalquant.evaluation import (
    bootstrap_sharpe_ci,
    cost_curve,
    deflated_sharpe,
    null_model_sharpe,
    walk_forward,
)


def test_bootstrap_ci_contains_true_sharpe():
    # make 1500 returns with a known positive drift
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.01, 1500))
    true_sharpe = r.mean() / r.std() * 252**0.5
    lo, hi = bootstrap_sharpe_ci(r)
    assert lo < true_sharpe < hi


def test_dsr_penalises_more_trials():
    dsr_1 = deflated_sharpe(0.05, n_trials=1, n_obs=1000)
    dsr_100 = deflated_sharpe(0.05, n_trials=100, n_obs=1000)
    assert dsr_1 > dsr_100


def test_dsr_returns_probability():
    p = deflated_sharpe(0.05, n_trials=10, n_obs=1000)
    assert 0 <= p <= 1


positions_fn = lambda p: pd.Series(1.0, index=p.index)


def test_walk_forward_length():
    price = pd.Series(100 * (1 + pd.Series(np.random.normal(0, 0.01, 500))).cumprod().values)
    positions_fn = lambda p: pd.Series(1.0, index=p.index)
    result = walk_forward(price, positions_fn, n_splits=5)
    assert len(result) > 0
    assert len(result) < len(price)


def test_null_model_percentile_in_range():
    prices = pd.Series(
        100 * (1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 500))).cumprod().values,
        index=pd.date_range("2020-01-01", periods=500, freq="B"),
    )
    positions_fn = lambda p: pd.Series(1.0, index=p.index)
    _, _, pct = null_model_sharpe(prices, positions_fn, n=100)
    assert 0 <= pct <= 100


def test_cost_curve_decreases():
    prices = pd.Series(
        100 * (1 + pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 500))).cumprod().values,
        index=pd.date_range("2020-01-01", periods=500, freq="B"),
    )
    positions = pd.Series(1.0, index=prices.index)
    df = cost_curve(prices, positions, costs=[0, 10, 50])
    assert df["sharpe"].iloc[0] > df["sharpe"].iloc[-1]
