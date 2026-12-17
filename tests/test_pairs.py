import numpy as np
import pandas as pd
import pytest

from causalquant.pairs import pair_net_returns, pair_positions, pair_returns


def make_pair(n=300, seed=0):
    rng = np.random.default_rng(seed)
    log_b = 4.6 + np.cumsum(rng.normal(0, 0.01, n))
    a = pd.Series(np.exp(2 * log_b + rng.normal(0, 0.01, n)))
    b = pd.Series(np.exp(log_b))
    return a, b


def test_positions_never_use_todays_return():
    a, b = make_pair()
    pos = pair_positions(a, b, beta=2.0, alpha=1.0)
    a2 = a.copy()
    a2.iloc[-1] = a2.iloc[-1] * 1.5
    pos2 = pair_positions(a2, b, beta=2.0, alpha=1.0)
    assert pos.iloc[:-1].equals(pos2.iloc[:-1])


def test_flat_positions_earn_nothing():
    a, b = make_pair()
    pos = pd.Series(0.0, index=a.index)
    r = pair_returns(a, b, beta=2.0, positions=pos)
    assert (r == 0).all()


def test_pair_returns_drop_first_day():
    a, b = make_pair()
    pos = pd.Series(1.0, index=a.index)
    r = pair_returns(a, b, beta=2.0, positions=pos)
    assert r.index[0] == a.index[1]


idx = pd.date_range("2024-01-01", periods=5)
flat = pd.Series(100.0, index=idx)


def test_borrow_charges_only_the_short_leg():
    pos = pd.Series([0, 1, 1, 1, 1], index=idx)
    net = pair_net_returns(flat, flat, 1.0, pos, buy_cost=0.0, sell_cost=0.0, borrow=0.005)
    assert net.iloc[0] == 0.0
    assert net.iloc[1:].tolist() == pytest.approx([-0.5 * 0.005 / 252] * 3)


def test_entry_and_exit_pay_per_leg_costs():
    pos = pd.Series([0, 1, 1, 0, 0], index=idx)
    net = pair_net_returns(flat, flat, 1.0, pos, borrow=0.0)
    assert net.tolist() == pytest.approx([0.0, -0.0011, 0.0, -0.0011])


def test_costs_never_help():
    a = pd.Series([100, 103, 99, 104, 101.0], index=idx)
    other = pd.Series([50, 49, 52, 51, 53.0], index=idx)
    pos = pd.Series([0, 1, -1, 1, 0], index=idx)
    free = pair_net_returns(a, other, 1.0, pos, 0.0, 0.0, 0.0)
    paid = pair_net_returns(a, other, 1.0, pos)
    assert (paid <= free).all()


def test_wrong_index_is_rejected():
    with pytest.raises(ValueError):
        pair_net_returns(flat, flat, 1.0, pd.Series([0, 1, 1, 0, 0]))


def test_zero_cost_net_equals_gross():
    a = pd.Series([100, 103, 99, 104, 101.0], index=idx)
    b = pd.Series([50, 49, 52, 51, 53.0], index=idx)
    pos = pd.Series([0, 1, -1, 1, 0], index=idx)
    g = pair_returns(a, b, 0.47, pos)
    n = pair_net_returns(a, b, 0.47, pos, 0.0, 0.0, 0.0)
    assert (g - n.loc[g.index]).abs().max() < 1e-12
