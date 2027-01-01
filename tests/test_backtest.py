import numpy as np
import pandas as pd
import pytest

from causalquant.backtest import *

dates = pd.date_range("2024-01-01", periods=4)
prices = pd.Series([100.0, 110.0, 99.0, 108.9], index=dates)


def test_shift_hand_example():
    positions = pd.Series([0, 1, 0, 1], index=dates)
    returns = strategy_returns(prices, positions)
    total = (1 + returns).prod() - 1
    assert round(total, 4) == -0.10


def test_last_decision_changes_nothing():
    a = pd.Series([0, 1, 0, 1], index=dates)
    b = pd.Series([0, 1, 0, 0], index=dates)  # only the last decision differs
    assert strategy_returns(prices, a).equals(strategy_returns(prices, b))


def test_wrong_index_is_rejected():
    positions = pd.Series([0, 1, 0, 1])  # index is 0,1,2,3 instead of dates
    with pytest.raises(ValueError):
        strategy_returns(prices, positions)


def test_zero_costs_equal_gross():
    positions = pd.Series([0, 1, 1, 0], index=dates)
    gross = strategy_returns(prices, positions)
    net = net_returns(prices, positions, buy_cost=0.0, sell_cost=0.0)
    assert net.equals(gross)


def test_one_entry_pays_buy_cost_once():
    positions = pd.Series([0, 1, 1, 1], index=dates)
    net = net_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010)
    assert round(net.iloc[0], 4) == 0.0
    assert round(net.iloc[1], 4) == -0.1012
    assert round(net.iloc[2], 4) == 0.1


def test_costs_never_help():
    positions = pd.Series([0, 1, 0, 1], index=dates)
    gross = strategy_returns(prices, positions)
    net = net_returns(prices, positions)
    assert (net <= gross).all()


sample = pd.Series([0.10, -0.10, 0.05])


def test_max_drawdown():
    assert round(max_drawdown(sample), 6) == -0.10


def test_max_drawdown_first_day_loss():
    assert round(max_drawdown(pd.Series([-0.05, 0.02])), 6) == -0.05


def test_longest_drawdown_days():
    assert longest_drawdown_days(sample) == 2


def test_win_rate():
    assert round(win_rate(sample), 4) == 0.6667


def test_win_rate_ignores_zero_days():
    assert win_rate(pd.Series([0.0, 0.0, 0.1, -0.1])) == 0.5


def test_profit_factor():
    assert round(profit_factor(sample), 6) == 1.5


def test_turnover():
    assert turnover(pd.Series([0, 1, 1, 0])) == 0.5


def test_sharpe_ignores_size():
    assert round(sharpe(sample), 6) == round(sharpe(2 * sample), 6)


two = pd.DataFrame({"A": prices, "B": prices})
both_in = pd.DataFrame({"A": [0, 1, 1, 1], "B": [0, 1, 1, 1]}, index=dates)
one_in = pd.DataFrame({"A": [0, 1, 1, 1], "B": [0, 0, 0, 0]}, index=dates)


def test_two_identical_stocks_match_one_stock():
    single = net_returns(prices, both_in["A"])
    port = portfolio_returns(two, both_in)
    assert (port - single).abs().max() < 1e-12


def test_idle_stock_halves_the_return():
    single = net_returns(prices, one_in["A"])
    port = portfolio_returns(two, one_in)
    assert (port - single / 2).abs().max() < 1e-12


def test_wrong_columns_are_rejected():
    renamed = both_in.rename(columns={"B": "C"})
    with pytest.raises(ValueError):
        portfolio_returns(two, renamed)


def make_prices(days=1500):
    rng = np.random.default_rng(0)
    daily = rng.normal(0, 0.01, days)  # zero drift, 1% a day
    idx = pd.date_range("2018-01-01", periods=days, freq="B")
    return pd.Series(100 * (1 + daily).cumprod(), index=idx)


def average_random_sharpe(with_costs):
    p = make_prices()
    rng = np.random.default_rng(1)
    results = []
    for _ in range(200):
        pos = pd.Series(rng.choice([-1, 1], size=len(p)), index=p.index)
        r = net_returns(p, pos) if with_costs else strategy_returns(p, pos)
        results.append(sharpe(r))
    return np.mean(results)


def test_random_strategies_earn_nothing_before_costs():
    assert abs(average_random_sharpe(with_costs=False)) < 0.1


def test_random_strategies_lose_after_costs():
    assert average_random_sharpe(with_costs=True) < -1.0


def test_a_cheater_looks_amazing():
    p = make_prices()
    tomorrow = p.pct_change().shift(-1)  # looks at the future on purpose
    pos = np.sign(tomorrow).fillna(0)
    assert sharpe(strategy_returns(p, pos)) > 10


def test_changing_a_decision_never_changes_earlier_returns():
    p = make_prices(days=200)
    rng = np.random.default_rng(2)
    base = pd.Series(rng.choice([-1, 0, 1], size=len(p)), index=p.index)
    r_base = net_returns(p, base)
    for t in [10, 50, 100, 150]:
        changed = base.copy()
        changed.iloc[t] = 1 if base.iloc[t] != 1 else -1
        r_changed = net_returns(p, changed)
        day = p.index[t]
        assert r_base.loc[:day].equals(r_changed.loc[:day])


def noise(sd, n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(0, sd, n), index=idx)


def test_overlay_never_uses_the_future():
    r = noise(0.02)
    changed = r.copy()
    changed.iloc[60:] = noise(0.05, seed=9).iloc[60:]
    assert np.allclose(risk_overlay(r).iloc[:60], risk_overlay(changed).iloc[:60])


def test_overlay_leaves_calm_returns_alone():
    r = noise(0.001)
    assert np.allclose(risk_overlay(r, max_dd=0.99), r)


def test_overlay_shrinks_wild_returns():
    r = noise(0.03)
    out = risk_overlay(r, max_dd=0.99)
    assert out.iloc[40:].std() < 0.5 * r.iloc[40:].std()


def test_drawdown_stop_goes_flat_then_resumes():
    idx = pd.date_range("2024-01-01", periods=70, freq="B")
    r = pd.Series([-0.05] * 10 + [0.01] * 60, index=idx)
    out = risk_overlay(r, max_dd=0.15, cooldown=5)
    assert out.iloc[3] == -0.05  # 4th loss: equity is 18.5% below peak, stop triggers
    assert (out.iloc[4:9] == 0).all()  # flat for the cooldown
    assert out.iloc[9] != 0  # trading again


def test_overlay_scaling_ignores_the_same_days_return():
    r = noise(0.02)
    base = risk_overlay(r, max_dd=0.99)
    for t in (40, 60, 80):
        changed = r.copy()
        changed.iloc[t] = 3 * r.iloc[t]
        out = risk_overlay(changed, max_dd=0.99)
        assert np.isclose(out.iloc[t], 3 * base.iloc[t])  # the scale was decided before day t
        assert np.allclose(out.iloc[:t], base.iloc[:t])
