import numpy as np
import pandas as pd

from causalquant.backtest import portfolio_returns
from causalquant.evaluation import (
    GRID,
    bootstrap_sharpe_ci,
    cost_curve,
    deflated_sharpe,
    grid_returns,
    null_model_sharpe,
    pbo,
    purged_kfold_picks,
    walk_forward,
    walk_forward_fit,
)
from causalquant.signals import zscore_positions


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


def make_rets(n=600, cols=18, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (n, cols)))


def test_grid_returns_matches_direct_run():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    prices = pd.DataFrame(
        100 * (1 + rng.normal(0, 0.01, (300, 3))).cumprod(axis=0),
        index=idx,
        columns=["A", "B", "C"],
    )
    g = grid_returns(prices)
    assert g.shape[1] == 18
    i = GRID.index((20, -1.0, 0.0))
    pos = prices.apply(lambda c: zscore_positions(c, window=20, entry=-1.0, exit_=0.0))
    pd.testing.assert_series_equal(g[i], portfolio_returns(prices, pos), check_names=False)


def test_walk_forward_fit_stitches_five_test_blocks():
    rets = make_rets()
    stitched, picks = walk_forward_fit(rets)
    b = np.linspace(0, len(rets), 7).astype(int)
    assert len(picks) == 5
    assert len(stitched) == len(rets) - b[1]
    assert stitched.index[0] == b[1]


def test_walk_forward_picks_ignore_the_future():
    rets = make_rets()
    _, picks = walk_forward_fit(rets)
    b = np.linspace(0, len(rets), 7).astype(int)
    changed = rets.copy()
    changed.iloc[b[3] :, 4] = 0.05  # rewrite the future of folds 1-3
    _, picks2 = walk_forward_fit(changed)
    assert picks[:3] == picks2[:3]


def test_ties_go_to_the_earliest_setting():
    rets = pd.DataFrame(0.0, index=range(600), columns=range(18))
    _, picks = walk_forward_fit(rets)
    assert picks == [0, 0, 0, 0, 0]


def test_purged_kfold_drops_the_embargo_zone():
    rets = make_rets(seed=3)
    rets[5] = 0.0
    b = np.linspace(0, len(rets), 7).astype(int)
    rets.iloc[b[1] : b[1] + 30, 5] = 0.05  # spike just after block 0
    picks = purged_kfold_picks(rets)
    assert picks["pick"].iloc[0] != 5  # spike is inside the embargo: hidden
    assert picks["pick"].iloc[3] == 5  # for fold 3 the spike is ordinary training data


def test_pbo_is_zero_when_one_setting_is_truly_better():
    rets = make_rets(n=800)
    rets[0] += 0.003
    assert pbo(rets) == 0.0


def test_pbo_is_near_half_on_pure_noise():
    assert 0.2 < pbo(make_rets(n=800)) < 0.8


def test_null_model_is_reproducible():
    prices = pd.Series(
        100 * (1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))).cumprod().values,
        index=pd.date_range("2020-01-01", periods=300, freq="B"),
    )
    fn = lambda p: pd.Series(1.0, index=p.index)
    a, _, _ = null_model_sharpe(prices, fn, n=50)
    b, _, _ = null_model_sharpe(prices, fn, n=50)
    assert (a == b).all()
