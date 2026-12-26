import numpy as np
import pandas as pd
import pytest
import torch

from causalquant.backtest import net_returns, portfolio_returns, sharpe, strategy_returns
from causalquant.backtest_batch import (
    batch_net_returns,
    batch_portfolio_returns,
    batch_sharpe,
    null_percentile_batch,
    torch_net_returns,
    torch_sharpe,
)


def make_prices(days=300, cols=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03", periods=days, freq="B")
    p = 100 * (1 + rng.normal(0, 0.01, (days, cols))).cumprod(axis=0)
    return pd.DataFrame(p, index=idx, columns=[f"S{i}" for i in range(cols)])


def random_positions(shape, seed):
    return np.random.default_rng(seed).choice([-1.0, 0.0, 1.0], size=shape)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_batch_matches_pandas_single_asset(seed):
    prices = make_prices(cols=1, seed=seed)["S0"]
    pos = random_positions((25, len(prices)), seed)
    got = batch_net_returns(prices.to_numpy(), pos)
    for i in range(25):
        want = net_returns(prices, pd.Series(pos[i], index=prices.index))
        np.testing.assert_allclose(got[i], want.to_numpy(), atol=1e-12)
    want_sharpe = [sharpe(pd.Series(row)) for row in got]
    np.testing.assert_allclose(batch_sharpe(got), want_sharpe, atol=1e-9)


def test_zero_costs_equal_gross_returns():
    prices = make_prices(cols=1)["S0"]
    pos = random_positions((5, len(prices)), 3)
    got = batch_net_returns(prices.to_numpy(), pos, 0.0, 0.0)
    for i in range(5):
        want = strategy_returns(prices, pd.Series(pos[i], index=prices.index))
        np.testing.assert_allclose(got[i], want.to_numpy(), atol=1e-12)


def test_portfolio_matches_pandas():
    prices = make_prices(cols=5)
    pos = random_positions((4, len(prices), 5), 4)
    for buy, sell in ((0.0, 0.0), (0.0012, 0.0010)):
        got = batch_portfolio_returns(prices.to_numpy(), pos, buy, sell)
        for i in range(4):
            frame = pd.DataFrame(pos[i], index=prices.index, columns=prices.columns)
            want = portfolio_returns(prices, frame, buy, sell)
            np.testing.assert_allclose(got[i], want.to_numpy(), atol=1e-12)


def test_changing_a_decision_never_changes_earlier_returns():
    prices = make_prices(cols=1)["S0"].to_numpy()
    pos = random_positions((3, len(prices)), 5)
    base = batch_net_returns(prices, pos)
    for t in (10, 100, 200):
        changed = pos.copy()
        changed[:, t] = np.where(pos[:, t] == 1.0, -1.0, 1.0)
        after = batch_net_returns(prices, changed)
        np.testing.assert_array_equal(base[:, :t], after[:, :t])
        assert not np.array_equal(base[:, t:], after[:, t:])


def test_sharpe_of_constant_returns_is_zero():
    assert (batch_sharpe(np.zeros((3, 50))) == 0).all()


def test_torch_cpu_matches_numpy():
    prices = make_prices(cols=1)["S0"].to_numpy()
    pos = random_positions((10, len(prices)), 6)
    want = batch_net_returns(prices, pos)
    got = torch_net_returns(torch.tensor(prices), torch.tensor(pos))
    np.testing.assert_allclose(got.numpy(), want, atol=1e-12)
    np.testing.assert_allclose(torch_sharpe(got).numpy(), batch_sharpe(want), atol=1e-9)


def test_null_percentile_is_reproducible_and_in_range():
    prices = make_prices(cols=3).to_numpy()
    a, null_a = null_percentile_batch(prices, 0.3, n=40, seed=7, chunk=16)
    b, null_b = null_percentile_batch(prices, 0.3, n=40, seed=7, chunk=16)
    assert a == b
    assert 0 <= a <= 100
    assert len(null_a) == 40
    np.testing.assert_array_equal(null_a, null_b)
