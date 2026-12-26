from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint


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


def engle_granger_p(a, b):
    """p-value that log(a) and log(b) are cointegrated."""
    _t_stat, p_value, _crit_values = coint(np.log(a), np.log(b))
    return p_value


def scan_pairs(prices):
    """Test every pair once (column order). Returns a DataFrame: a, b, pvalue."""
    rows = []
    for a, b in combinations(prices.columns, 2):
        rows.append((a, b, engle_granger_p(prices[a], prices[b])))
    return pd.DataFrame(rows, columns=["a", "b", "pvalue"])


def ols_hedge(a, b):
    """Fit log(a) = beta * log(b) + alpha. Returns (beta, alpha)."""
    beta, alpha = np.polyfit(np.log(b), np.log(a), 1)
    return beta, alpha


def spread(a, b, beta, alpha):
    """Spread = log(a) - beta * log(b) - alpha, with beta and alpha GIVEN."""
    return np.log(a) - beta * np.log(b) - alpha


def select_pairs(scan, q=0.05):
    """BH selection. scan has columns a, b, pvalue. Returns the kept rows."""
    if scan.empty:
        return scan.copy()

    ranked = scan.sort_values("pvalue").reset_index(drop=True)
    m = len(ranked)

    # threshold for row i (rank i+1) is (i + 1) / m * q
    thresholds = (np.arange(1, m + 1) / m) * q

    # which rows have pvalue <= threshold?
    passing = ranked["pvalue"] <= thresholds

    # if none pass, return an empty frame; else keep rows 0..last passing index
    if not passing.any():
        return ranked.iloc[0:0]

    last_idx = passing[passing].index[-1]
    return ranked.iloc[: last_idx + 1]


def pair_survival(form, trade, pairs):
    """For each selected pair, fit on `form`, test the spread on `trade`.

    pairs has columns a, b. Returns a DataFrame: a, b, beta, alpha, p_trade.
    """
    rows = []
    for a, b in zip(pairs["a"], pairs["b"]):
        beta, alpha = ols_hedge(form[a], form[b])
        s = spread(trade[a], trade[b], beta, alpha)
        p = adfuller(s.dropna(), result_object=False)[1]
        rows.append((a, b, beta, alpha, p))
    return pd.DataFrame(rows, columns=["a", "b", "beta", "alpha", "p_trade"])


def market_vol(prices, window=20):
    """Std of the last `window` equal-weight market returns, ending today."""
    return prices.pct_change().mean(axis=1).rolling(window).std()


def stressed_flags(prices, n_blocks=6, embargo=10, window=20, q=75):
    """True for return-days in the STRESSED regime, only inside test blocks 2..n_blocks.

    The flag for return-day s compares market vol at the close of day s-1 with the q-th
    percentile of vol over the fold's training days (before the block start minus `embargo`).
    Days before the first test block are never flagged. Uses past data only.
    """
    vol = market_vol(prices, window)
    lagged = vol.shift(1)
    b = np.linspace(0, len(prices), n_blocks + 1).astype(int)
    out = pd.Series(False, index=prices.index)
    for i in range(1, n_blocks):
        threshold = np.nanpercentile(vol.iloc[: max(b[i] - embargo, 0)], q)
        out.iloc[b[i] : b[i + 1]] = (lagged.iloc[b[i] : b[i + 1]] > threshold).to_numpy()
    return out
