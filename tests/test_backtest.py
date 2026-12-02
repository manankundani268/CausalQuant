import pandas as pd
import pytest

from causalquant.backtest import net_returns, strategy_returns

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
