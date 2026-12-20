import numpy as np
import pandas as pd

from causalquant.signals import zscore


def vol20(prices):
    """Std of the last 20 daily returns. Uses only days up to and including today."""
    return prices.pct_change().rolling(20).std()


def make_features(prices):
    """Long table (date, ticker) x [ret1, ret5, ret20, vol20, z20]. Past data only."""
    cols = {
        "ret1": prices.pct_change(1),
        "ret5": prices.pct_change(5),
        "ret20": prices.pct_change(20),
        "vol20": vol20(prices),
        "z20": zscore(prices, 20),
    }
    idx = pd.MultiIndex.from_product([prices.index, prices.columns], names=["date", "ticker"])
    return pd.DataFrame({k: v.to_numpy().ravel() for k, v in cols.items()}, index=idx)


def triple_barrier(prices, vol, horizon=10, mult=1.5):
    """Label 1 if the upper barrier is hit first, else 0. t1 is the day it was decided.

    The last `horizon` days get NaN: their future is not fully known.
    """
    p, v = prices.to_numpy(), vol.to_numpy()
    n = len(p)
    labels = np.full(p.shape, np.nan)
    ends = np.full(p.shape, -1)
    for j in range(p.shape[1]):
        for t in range(n - horizon):
            if np.isnan(v[t, j]) or np.isnan(p[t, j]):
                continue
            up, lo = p[t, j] * (1 + mult * v[t, j]), p[t, j] * (1 - mult * v[t, j])
            label, end = 0.0, t + horizon
            for k in range(t + 1, t + horizon + 1):
                if p[k, j] >= up:
                    label, end = 1.0, k
                    break
                if p[k, j] <= lo:
                    label, end = 0.0, k
                    break
            labels[t, j], ends[t, j] = label, end
    days = prices.index.to_numpy()
    t1 = np.where(ends >= 0, days[np.clip(ends, 0, None)], np.datetime64("NaT", "ns"))
    idx = pd.MultiIndex.from_product([prices.index, prices.columns], names=["date", "ticker"])
    return pd.DataFrame({"label": labels.ravel(), "t1": t1.ravel()}, index=idx)


def make_windows(prices, length=20):
    """Array (dates * tickers, length, 2): last `length` days of [ret1, vol20] per row.

    Rows are in the same order as make_features. Row for day t ends at day t.
    Incomplete windows (the first ~39 days) contain NaN.
    """
    n_days, n_tickers = prices.shape
    out = []
    for chan in (prices.pct_change(), vol20(prices)):
        pad = np.full((length - 1, n_tickers), np.nan)  # NaN before day 0
        padded = np.vstack([pad, chan.to_numpy()])
        out.append(np.lib.stride_tricks.sliding_window_view(padded, length, axis=0))
    x = np.stack(out, axis=-1)  # (days, tickers, length, 2)
    return x.reshape(n_days * n_tickers, length, 2)
