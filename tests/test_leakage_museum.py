import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter

from causalquant.backtest import sharpe, strategy_returns
from causalquant.signals import kalman_filter, zscore

# ---------- helpers ----------


def random_prices(seed, days=1500):
    rng = np.random.default_rng(seed)
    daily = rng.normal(0, 0.01, days)  # zero drift: any profit is fake
    return pd.Series(100 * (1 + daily).cumprod())


def sharpe_of_line_rule(line_function, prices):
    """Hold the stock when its price is below the line, otherwise stay out."""
    line = line_function(prices)
    positions = (prices < line).astype(float)
    return sharpe(strategy_returns(prices, positions))


def average_sharpe(line_function, n=50):
    return np.mean([sharpe_of_line_rule(line_function, random_prices(s)) for s in range(n)])


def is_causal(line_function, prices, cuts=(50, 100, 150)):
    """True if chopping off the future never changes the past."""
    full = line_function(prices)
    for t in cuts:
        chopped = line_function(prices.iloc[: t + 1])
        if not np.allclose(full.iloc[: t + 1], chopped):
            return False
    return True


# ---------- Exhibit 1: centered z-score (your existing code) ----------


def leaky_zscore(prices, window):
    roll_mean = prices.rolling(window, center=True).mean()
    roll_std = prices.rolling(window, center=True).std()
    return (prices - roll_mean) / roll_std


def sharpe_of_rule(signal_function, prices, window=10):
    z = signal_function(prices, window)
    positions = (z < 0).astype(float)
    return sharpe(strategy_returns(prices, positions))


def test_centered_window_creates_fake_sharpe():
    honest, leaky = [], []
    for seed in range(50):
        prices = random_prices(seed)
        honest.append(sharpe_of_rule(zscore, prices))
        leaky.append(sharpe_of_rule(leaky_zscore, prices))
    print("ex1 honest:", np.mean(honest), "leaky:", np.mean(leaky))
    assert abs(np.mean(honest)) < 0.3
    assert np.mean(leaky) > np.mean(honest) + 1


# ---------- Exhibit 2: filtfilt ----------

B, A = butter(2, 0.1)  # gentle low-pass filter


def honest_smooth(prices):
    start = prices.iloc[0]  # start the filter at the first price, not at 0
    out = lfilter(B, A, prices - start) + start
    return pd.Series(out, index=prices.index)


def leaky_smooth(prices):
    start = prices.iloc[0]
    out = filtfilt(B, A, prices - start) + start
    return pd.Series(out, index=prices.index)


def test_filtfilt_creates_fake_sharpe():
    honest, leaky = average_sharpe(honest_smooth), average_sharpe(leaky_smooth)
    print("ex2 honest:", honest, "leaky:", leaky)
    assert abs(honest) < 0.3
    assert leaky > honest + 1


def test_filtfilt_is_not_causal():
    prices = random_prices(0, days=200)
    assert is_causal(honest_smooth, prices)
    assert not is_causal(leaky_smooth, prices)


# ---------- Exhibit 3: Kalman smoother ----------


def kalman_smoother(prices, q, r):
    guess, p = prices.iloc[0], 1.0
    f_guess, f_p = [], []
    for price in prices:  # forward pass: the normal filter
        p = p + q
        k = p / (p + r)
        guess = guess + k * (price - guess)
        p = (1 - k) * p
        f_guess.append(guess)
        f_p.append(p)
    smooth = f_guess.copy()
    for t in range(len(prices) - 2, -1, -1):  # backward pass: uses later days
        c = f_p[t] / (f_p[t] + q)
        smooth[t] = f_guess[t] + c * (smooth[t + 1] - f_guess[t])
    return pd.Series(smooth, index=prices.index)


def honest_kalman(prices):
    return kalman_filter(prices, q=0.1, r=1.0)


def leaky_kalman(prices):
    return kalman_smoother(prices, q=0.1, r=1.0)


def test_kalman_smoother_matches_filter_on_last_day():
    prices = random_prices(0, days=200)
    f, s = honest_kalman(prices), leaky_kalman(prices)
    assert round(f.iloc[-1], 8) == round(s.iloc[-1], 8)  # nothing comes after the last day


def test_kalman_smoother_creates_fake_sharpe():
    honest, leaky = average_sharpe(honest_kalman), average_sharpe(leaky_kalman)
    print("ex3 honest:", honest, "leaky:", leaky)
    assert abs(honest) < 0.3
    assert leaky > honest + 1


def test_kalman_smoother_is_not_causal():
    prices = random_prices(0, days=200)
    assert is_causal(honest_kalman, prices)
    assert not is_causal(leaky_kalman, prices)


# ---------- Exhibit 4: whole-history average ----------


def honest_mean(prices):
    return prices.expanding().mean()  # on day t: days 1 to t only


def leaky_mean(prices):
    return pd.Series(prices.mean(), index=prices.index)  # all days, including later ones


def test_whole_history_creates_fake_sharpe():
    honest, leaky = average_sharpe(honest_mean), average_sharpe(leaky_mean)
    print("ex4 honest:", honest, "leaky:", leaky)
    assert abs(honest) < 0.3
    assert leaky > honest  # smaller guess: this rule trades rarely


def test_whole_history_is_not_causal():
    prices = random_prices(0, days=200)
    assert is_causal(honest_mean, prices)
    assert not is_causal(leaky_mean, prices)
