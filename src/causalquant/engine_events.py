import pandas as pd


def _leg_cost(prev_w, w, buy_cost, sell_cost, borrow):
    """Cost of moving one leg from weight prev_w to w, plus one day of borrow if short."""
    change = w - prev_w
    cost = max(change, 0.0) * buy_cost + max(-change, 0.0) * sell_cost
    cost += max(-w, 0.0) * borrow / 252
    return cost


def event_net_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """Single asset, day by day. Day i uses prices up to i and decisions up to i-1."""
    if not prices.index.equals(positions.index):
        raise ValueError("prices and positions must have same index")

    out = []
    prev_w = 0.0
    for i in range(1, len(prices)):
        w = float(positions.iloc[i - 1])  # decided at the close of day i-1
        ret = prices.iloc[i] / prices.iloc[i - 1] - 1
        out.append(w * ret - _leg_cost(prev_w, w, buy_cost, sell_cost, 0.0))
        prev_w = w
    return pd.Series(out, index=prices.index[1:])


def event_pair_net_returns(a, b, beta, positions, buy_cost=0.0012, sell_cost=0.0010, borrow=0.005):
    """Pair version: same weights as pair_returns, built from the previous close."""
    if not (a.index.equals(b.index) and a.index.equals(positions.index)):
        raise ValueError("a, b and positions must have the same index")

    out = []
    prev_wa = prev_wb = 0.0
    for i in range(1, len(a)):
        pa, pb = a.iloc[i - 1], b.iloc[i - 1]
        total = pa + beta * pb
        pos = float(positions.iloc[i - 1])
        wa = pos * pa / total
        wb = -pos * beta * pb / total
        gross = wa * (a.iloc[i] / pa - 1) + wb * (b.iloc[i] / pb - 1)
        cost = _leg_cost(prev_wa, wa, buy_cost, sell_cost, borrow)
        cost += _leg_cost(prev_wb, wb, buy_cost, sell_cost, borrow)
        out.append(gross - cost)
        prev_wa, prev_wb = wa, wb
    return pd.Series(out, index=a.index[1:])
