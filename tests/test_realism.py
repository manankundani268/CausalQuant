import pandas as pd
import pytest

from causalquant.backtest import net_returns
from causalquant.realism import circuit_days, delay_positions

dates = pd.date_range("2024-01-01", periods=5)


def test_circuit_days_finds_big_moves():
    prices = pd.DataFrame(
        {"A": [100, 125, 125, 125, 99.0], "B": [50, 50, 50, 50, 50.0]}, index=dates
    )
    found = circuit_days(prices, band=0.20)
    assert list(found) == [dates[1], dates[4]]  # +25% and -20.8%


def test_no_circuit_days_on_calm_prices():
    prices = pd.DataFrame({"A": [100, 101, 102, 101, 100.0]}, index=dates)
    assert len(circuit_days(prices)) == 0


def test_delay_shifts_decisions():
    pos = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0], index=dates)
    assert delay_positions(pos, 1).tolist() == [0.0, 1.0, 0.0, 1.0, 1.0]


def test_zero_delay_changes_nothing():
    pos = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0], index=dates)
    assert delay_positions(pos, 0).equals(pos)


def test_negative_delay_is_rejected():
    with pytest.raises(ValueError):
        delay_positions(pd.Series([1.0], index=dates[:1]), -1)


def test_delay_cannot_see_the_future():
    prices = pd.Series([100, 103, 99, 104, 101.0], index=dates)
    a = pd.Series([1.0, 0.0, 1.0, 1.0, 0.0], index=dates)
    b = a.copy()
    b.iloc[-2:] = [0.0, 1.0]  # change only the last two decisions
    ra = net_returns(prices, delay_positions(a, 1))
    rb = net_returns(prices, delay_positions(b, 1))
    assert ra.iloc[:2].equals(rb.iloc[:2])
