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
