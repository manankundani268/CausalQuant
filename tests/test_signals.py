import numpy as np
import pandas as pd
import pytest

from causalquant.signals import zscore


def test_zscore_hand_example():
    prices = pd.Series([50.0, 52.0, 48.0, 50.0, 40.0])
    z = zscore(prices, window=5)
    assert z.iloc[:4].isna().all()
    assert round(z.iloc[-1], 3) == -1.706


def make_prices():
    rng = np.random.default_rng(0)
    return pd.Series(100 * (1 + rng.normal(0, 0.01, 100)).cumprod())


def test_zscore_is_causal():
    prices = make_prices()
    full = zscore(prices, window=10)
    for t in [20, 50, 80]:
        chopped = zscore(prices.iloc[: t + 1], window=10)
        pd.testing.assert_series_equal(full.iloc[: t + 1], chopped)


def leaky_zscore(prices, window):
    roll_mean = prices.rolling(window, center=True).mean()
    roll_std = prices.rolling(window, center=True).std()
    return (prices - roll_mean) / roll_std


def test_leaky_zscore_is_caught():
    prices = make_prices()
    full = leaky_zscore(prices, window=10)
    for t in [20, 50, 80]:
        chopped = leaky_zscore(prices.iloc[: t + 1], window=10)
        with pytest.raises(AssertionError):
            pd.testing.assert_series_equal(full.iloc[: t + 1], chopped)
