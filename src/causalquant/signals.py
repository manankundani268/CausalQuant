import numpy as np
import pandas as pd


def zscore(prices, window):
    roll_mean = prices.rolling(window).mean()
    roll_std = prices.rolling(window).std()
    return (prices - roll_mean) / roll_std


def kalman_filter(prices, q, r, guess0=None, p0=1.0):
    guess = prices.iloc[0] if guess0 is None else guess0
    p = p0
    out = []
    for price in prices:
        p = p + q
        k = p / (p + r)
        guess += k * (price - guess)
        p = (1 - k) * p
        out.append(guess)

    return pd.Series(out, index=prices.index)


def half_life(gap):
    data = pd.DataFrame({"change": gap.diff(), "lagged": gap.shift(1)}).dropna()
    b = np.polyfit(data["lagged"], data["change"], 1)[0]
    if b >= 0:
        return float("inf")
    elif b <= -1:
        return float("nan")
    else:
        return np.log(2) / -np.log(1 + b)


def zscore_positions(prices, window=20, entry=-1.0, exit_=0.0):
    """Long-only mean-reversion strategy from a rolling z-score.

    Buy when z < entry, hold until z > exit_, otherwise flat.
    """
    z = zscore(prices, window)
    pos = pd.Series(0.0, index=prices.index)
    held = False
    for i, (date, zi) in enumerate(z.items()):
        if pd.isna(zi):
            pos.iloc[i] = 0.0
        elif held:
            pos.iloc[i] = 1.0 if zi < exit_ else 0.0
            held = pos.iloc[i] == 1.0
        else:
            pos.iloc[i] = 1.0 if zi < entry else 0.0
            held = pos.iloc[i] == 1.0
    return pos
