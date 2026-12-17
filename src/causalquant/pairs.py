import numpy as np
import pandas as pd

from causalquant.signals import spread, zscore


def pair_positions(a, b, beta, alpha, window=30, entry=1.5, exit_=0.0):
    """+1 = long spread (long A, short B), -1 = short spread, 0 = flat.

    beta and alpha are GIVEN from formation. They are never refitted here.
    Exit is a cross: a long closes when z rises to exit_ or above,
    a short closes when z falls to exit_ or below.
    """
    s = spread(a, b, beta, alpha)
    z = zscore(s, window)
    pos = pd.Series(0.0, index=a.index)
    state = 0.0
    for i, zi in enumerate(z):
        if np.isnan(zi):
            state = 0.0
        elif state == 0.0:
            if zi < -entry:
                state = 1.0
            elif zi > entry:
                state = -1.0
        elif state == 1.0 and zi >= exit_ or state == -1.0 and zi <= exit_:
            state = 0.0
        pos.iloc[i] = state
    return pos


def pair_returns(a, b, beta, positions):
    """Daily pair return. A position decided at close t earns the return of day t+1."""
    ra = a.pct_change()
    rb = b.pct_change()
    total = a + beta * b
    wa = (a / total).shift(1)
    wb = ((beta * b) / total).shift(1)
    gross = positions.shift(1) * (wa * ra - wb * rb)
    return gross.dropna()


def pair_net_returns(a, b, beta, positions, buy_cost=0.0012, sell_cost=0.0010, borrow=0.005):
    """Pair returns after per-leg costs and short-leg borrow, same weights as pair_returns.

    Leg weights known at the decision close: A gets +wa, B gets -wb. Borrow is a yearly
    rate (placeholder 0.5%, not measured). Costs are charged on every change in a leg's
    weight, so daily weight drift counts as rebalancing.
    """
    if not (a.index.equals(b.index) and a.index.equals(positions.index)):
        raise ValueError("a, b and positions must have the same index")

    total = a + beta * b
    wa = (positions * a / total).shift(1).fillna(0.0)
    wb = -(positions * beta * b / total).shift(1).fillna(0.0)
    gross = wa * a.pct_change() + wb * b.pct_change()

    cost = pd.Series(0.0, index=a.index)
    for w in (wa, wb):
        change = w.diff().fillna(0.0)
        cost += change.clip(lower=0) * buy_cost + (-change).clip(lower=0) * sell_cost
        cost += (-w).clip(lower=0) * borrow / 252

    return (gross - cost).iloc[1:]
