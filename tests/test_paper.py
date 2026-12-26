import math

from causalquant.paper import equity, rebalance


def test_buy_hand_example():
    shares, cash, orders = rebalance({}, 1000.0, {"A": 1}, {"A": 100.0}, slot_value=500.0)
    assert shares == {"A": 5}
    assert math.isclose(cash, 1000 - 5 * 100 * 1.0012)
    assert orders == [("A", "buy", 5, 100.0, "filled")]


def test_sell_hand_example():
    shares, cash, orders = rebalance({"A": 5}, 499.4, {"A": 0}, {"A": 110.0}, slot_value=500.0)
    assert shares == {"A": 0}
    assert math.isclose(cash, 499.4 + 5 * 110 * 0.999)
    assert orders[0][1] == "sell"


def test_no_change_when_already_at_target():
    shares, cash, orders = rebalance({"A": 5}, 100.0, {"A": 1}, {"A": 100.0}, slot_value=500.0)
    assert (shares, cash, orders) == ({"A": 5}, 100.0, [])


def test_buy_is_rejected_when_cash_is_short():
    shares, cash, orders = rebalance({}, 100.0, {"A": 1}, {"A": 100.0}, slot_value=500.0)
    assert shares == {}
    assert cash == 100.0
    assert orders[0][-1] == "rejected_cash"


def test_missing_price_is_skipped_and_equity_marks_holdings():
    shares, _cash, orders = rebalance({"B": 2}, 0.0, {"B": 1}, {"B": float("nan")}, 500.0)
    assert shares == {"B": 2}
    assert orders == []
    assert equity({"B": 2, "A": 1}, 10.0, {"A": 100.0, "B": 50.0}) == 210.0
