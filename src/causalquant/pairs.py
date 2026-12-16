import numpy as np
import pandas as pd

from causalquant.signals import spread, zscore


def pair_positions(a, b, beta, alpha, window=30, entry=1.5, exit_=0.0):
    """+1 = long spread (long A, short B), -1 = short spread, 0 = flat.

    beta and alpha are GIVEN from formation. They are never refitted here.
    """
    s = spread(a, b, beta, alpha)
    z = zscore(s, window)
    pos = pd.Series(0.0, index=a.index)
    state = 0.0
    for i, zi in enumerate(z):
        if np.isnan(zi):
            pos.iloc[i] = 0.0
            state = 0.0
            continue
        if state == 0.0:
            if zi < -entry:
                state = 1.0
            elif zi > entry:
                state = -1.0
        elif (
            state == 1.0
            and zi > -exit_
            and abs(zi) < 0.5 * entry
            or state == -1.0
            and zi < exit_
            and abs(zi) < 0.5 * entry
        ):
            state = 0.0
        pos.iloc[i] = state
    return pos


def pair_returns(a, b, beta, positions):
    """Daily pair return. A position decided at close t earns the return of day t+1."""
    ra = a.pct_change()
    rb = b.pct_change()
    total = a + beta * b
    wa = a / total
    wb = (beta * b) / total
    gross = positions.shift(1) * (wa * ra - wb * rb)
    return gross.dropna()
