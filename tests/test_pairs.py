import numpy as np
import pandas as pd

from causalquant.pairs import pair_positions, pair_returns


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
