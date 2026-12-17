import numpy as np
import pandas as pd
import pytest

from causalquant.backtest import net_returns
from causalquant.engine_events import event_net_returns, event_pair_net_returns
from causalquant.pairs import pair_net_returns


def random_prices(seed, n=300):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(100 * (1 + rng.normal(0, 0.01, n)).cumprod(), index=idx)


def random_positions(seed, index):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.choice([-1.0, 0.0, 1.0], size=len(index)), index=index)


def test_hand_example():
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.Series([100.0, 110.0, 99.0, 108.9], index=dates)
    positions = pd.Series([0, 1, 0, 1], index=dates)
    r = event_net_returns(prices, positions)
    # day 2: buy at 110, price falls 10%, pay buy cost; day 3: sell cost only
    assert r.tolist() == pytest.approx([0.0, -0.1012, -0.0010])


def test_single_asset_agrees_with_vectorized():
    for seed in range(20):
        p = random_prices(seed)
        pos = random_positions(seed + 100, p.index)
        vec = net_returns(p, pos)
        ev = event_net_returns(p, pos)
        assert (vec - ev).abs().max() < 1e-9


def test_pair_agrees_with_vectorized():
    for seed in range(20):
        a = random_prices(seed)
        b = random_prices(seed + 50)
        pos = random_positions(seed + 100, a.index)
        vec = pair_net_returns(a, b, 0.47, pos)
        ev = event_pair_net_returns(a, b, 0.47, pos)
        assert (vec - ev).abs().max() < 1e-9


def test_last_decision_changes_nothing():
    p = random_prices(0, n=100)
    pos = random_positions(1, p.index)
    changed = pos.copy()
    changed.iloc[-1] = 1.0 if pos.iloc[-1] != 1.0 else -1.0
    assert event_net_returns(p, pos).equals(event_net_returns(p, changed))


def test_wrong_index_is_rejected():
    p = random_prices(0, n=10)
    with pytest.raises(ValueError):
        event_net_returns(p, pd.Series(0.0, index=range(10)))
