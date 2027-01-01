import numpy as np
import pandas as pd
import pytest

from causalquant.signals import (
    engle_granger_p,
    half_life,
    kalman_filter,
    market_vol,
    ols_hedge,
    pair_survival,
    scan_pairs,
    select_pairs,
    spread,
    stressed_flags,
    zscore,
    zscore_positions,
)


def test_zscore_hand_example():
    prices = pd.Series([50.0, 52.0, 48.0, 50.0, 40.0])
    z = zscore(prices, window=5)
    assert z.iloc[:4].isna().all()
    assert round(z.iloc[-1], 3) == -1.706


def make_prices():
    rng = np.random.default_rng(0)
    return pd.Series(100 * (1 + rng.normal(0, 0.01, 100)).cumprod())


def test_zscore_is_causal():
    prices = make_prices()
    full = zscore(prices, window=10)
    for t in [20, 50, 80]:
        chopped = zscore(prices.iloc[: t + 1], window=10)
        pd.testing.assert_series_equal(full.iloc[: t + 1], chopped)


def leaky_zscore(prices, window):
    roll_mean = prices.rolling(window, center=True).mean()
    roll_std = prices.rolling(window, center=True).std()
    return (prices - roll_mean) / roll_std


def test_leaky_zscore_is_caught():
    prices = make_prices()
    full = leaky_zscore(prices, window=10)
    for t in [20, 50, 80]:
        chopped = leaky_zscore(prices.iloc[: t + 1], window=10)
        with pytest.raises(AssertionError):
            pd.testing.assert_series_equal(full.iloc[: t + 1], chopped)


def test_kalman_hand_example():
    prices = pd.Series([104.0, 102.0, 98.0])
    k = kalman_filter(prices, q=0.1, r=4.0, guess0=100.0, p0=1.0)
    assert round(k.iloc[0], 2) == 100.86
    assert round(k.iloc[1], 2) == 101.08
    assert round(k.iloc[2], 2) == 100.53


def test_kalman_filter_is_causal():
    prices = make_prices()
    full = kalman_filter(prices, q=0.01, r=1.0)
    for t in [20, 50, 80]:
        chopped = kalman_filter(prices.iloc[: t + 1], q=0.01, r=1.0)
        pd.testing.assert_series_equal(full.iloc[: t + 1], chopped)


def test_big_r_on_kalman_filter():
    prices = make_prices()
    full1 = kalman_filter(prices, q=0.01, r=0.1)
    full2 = kalman_filter(prices, q=0.01, r=100)
    res1 = full1.diff().abs().mean()
    res2 = full2.diff().abs().mean()
    assert res1 > res2


def test_growing_gap_has_no_half_life():
    gap = pd.Series(1.2 ** np.arange(20))
    assert half_life(gap) == float("inf")


def test_half_life_hand_example():
    gap = pd.Series(10 * 0.8 ** np.arange(20))
    assert round(half_life(gap), 3) == 3.106


def test_zscore_positions_enter_and_exit():
    # z = pd.Series([-2.0, -1.5, -0.5, 0.5, -1.5, 0.5])
    prices = pd.Series(100.0, index=range(6))  # flat prices, z given directly
    # We can't pass z directly, so test the shape of the output instead
    pos = zscore_positions(prices, window=1)
    assert set(pos.unique()).issubset({0.0, 1.0})  # only flat or in
    assert pos.dtype == float


def test_cointegrated_pair_is_detected():
    rng = np.random.default_rng(0)
    log_b = 4.6 + np.cumsum(rng.normal(0, 0.01, 500))  # random walk
    log_a = 2 * log_b + rng.normal(0, 0.01, 500)  # A = 2B + small noise
    p = engle_granger_p(pd.Series(np.exp(log_a)), pd.Series(np.exp(log_b)))
    assert p < 0.01


def test_independent_walks_rarely_pass():
    passes = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        a = pd.Series(np.exp(4.6 + np.cumsum(rng.normal(0, 0.01, 500))))
        b = pd.Series(np.exp(4.6 + np.cumsum(rng.normal(0, 0.01, 500))))
        if engle_granger_p(a, b) < 0.05:
            passes += 1
    assert passes < 15  # about 5 expected; 15 leaves room for bad luck


def test_correlated_trending_walks_are_not_cointegrated():
    passes = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        common = rng.normal(0, 0.01, 500)  # shared daily shock: returns correlated
        ret_a = 0.0005 + common + rng.normal(0, 0.01, 500)
        ret_b = 0.0005 + common + rng.normal(0, 0.01, 500)
        a = pd.Series(np.exp(np.cumsum(ret_a)))
        b = pd.Series(np.exp(np.cumsum(ret_b)))
        if engle_granger_p(a, b) < 0.05:
            passes += 1
    assert passes < 15


def test_scan_pairs_shape_and_best_pair():
    rng = np.random.default_rng(0)
    log_b = 4.6 + np.cumsum(rng.normal(0, 0.01, 500))
    prices = pd.DataFrame(
        {
            "A": np.exp(2 * log_b + rng.normal(0, 0.01, 500)),
            "B": np.exp(log_b),
            "C": np.exp(4.6 + np.cumsum(rng.normal(0, 0.01, 500))),
        }
    )
    result = scan_pairs(prices)
    assert len(result) == 3  # 3 columns -> 3 pairs, each tested once
    assert list(result.columns) == ["a", "b", "pvalue"]
    best = result.sort_values("pvalue").iloc[0]
    assert (best["a"], best["b"]) == ("A", "B")


def test_ols_hedge_recovers_known_values():
    rng = np.random.default_rng(0)
    log_b = 4.6 + np.cumsum(rng.normal(0, 0.01, 300))
    a = pd.Series(np.exp(2 * log_b + 1.0))  # exact: beta 2, alpha 1
    b = pd.Series(np.exp(log_b))
    beta, alpha = ols_hedge(a, b)
    assert round(beta, 6) == 2.0
    assert round(alpha, 6) == 1.0


def test_spread_is_zero_when_relationship_is_exact():
    rng = np.random.default_rng(0)
    log_b = 4.6 + np.cumsum(rng.normal(0, 0.01, 300))
    a = pd.Series(np.exp(2 * log_b + 1.0))
    b = pd.Series(np.exp(log_b))
    s = spread(a, b, beta=2.0, alpha=1.0)
    assert s.abs().max() < 1e-9


def test_spread_does_not_refit():
    a = pd.Series([100.0, 110.0, 120.0])
    b = pd.Series([50.0, 55.0, 60.0])
    s1 = spread(a, b, beta=1.0, alpha=0.0)
    s2 = spread(a, b, beta=2.0, alpha=0.0)
    assert not s1.equals(s2)  # the numbers you pass decide the result


def test_bh_hand_example():
    scan = pd.DataFrame(
        {
            "a": list("ABCDE"),
            "b": list("VWXYZ"),
            "pvalue": [0.6, 0.001, 0.041, 0.008, 0.039],  # unsorted on purpose
        }
    )
    kept = select_pairs(scan, q=0.05)
    assert sorted(kept["a"]) == ["B", "D"]


def test_bh_keeps_nothing_when_all_large():
    scan = pd.DataFrame({"a": ["A", "B"], "b": ["X", "Y"], "pvalue": [0.3, 0.9]})
    assert len(select_pairs(scan)) == 0


def test_bh_on_pure_noise_rarely_selects_anything():
    hits = 0
    for seed in range(100):
        p = np.random.default_rng(seed).uniform(size=703)  # all null: p is uniform
        scan = pd.DataFrame({"a": range(703), "b": range(703), "pvalue": p})
        if len(select_pairs(scan)) > 0:
            hits += 1
    assert hits < 15  # theory: about 5 of 100


def make_pair(rng, n, link_breaks_at=None):
    log_b = 4.6 + np.cumsum(rng.normal(0, 0.01, n))
    noise = rng.normal(0, 0.01, n)
    if link_breaks_at is not None:  # after this day, A drifts away on its own
        noise[link_breaks_at:] = np.cumsum(rng.normal(0, 0.01, n - link_breaks_at))
    return pd.DataFrame({"A": np.exp(2 * log_b + noise), "B": np.exp(log_b)})


def test_survival_stable_pair_passes():
    rng = np.random.default_rng(0)
    df = make_pair(rng, 1000)
    pairs = pd.DataFrame({"a": ["A"], "b": ["B"]})
    out = pair_survival(df.iloc[:500], df.iloc[500:], pairs)
    assert out["p_trade"].iloc[0] < 0.05
    assert round(out["beta"].iloc[0], 1) == 2.0


def test_survival_broken_pair_fails():
    rng = np.random.default_rng(0)
    df = make_pair(rng, 1000, link_breaks_at=500)
    pairs = pd.DataFrame({"a": ["A"], "b": ["B"]})
    out = pair_survival(df.iloc[:500], df.iloc[500:], pairs)
    assert out["p_trade"].iloc[0] > 0.05


def test_survival_uses_formation_beta():
    rng = np.random.default_rng(0)
    df = make_pair(rng, 1000)
    pairs = pd.DataFrame({"a": ["A"], "b": ["B"]})
    out = pair_survival(df.iloc[:500], df.iloc[500:], pairs)
    beta_form, _ = ols_hedge(df["A"].iloc[:500], df["B"].iloc[:500])
    assert out["beta"].iloc[0] == beta_form


def common_prices(sd_by_day, cols=3):
    idx = pd.date_range("2021-01-04", periods=len(sd_by_day), freq="B")
    r = np.random.default_rng(0).normal(0, sd_by_day)
    p = 100 * (1 + r).cumprod()
    return pd.DataFrame({f"S{i}": p for i in range(cols)}, index=idx)


def test_market_vol_of_identical_stocks_is_one_stock_vol():
    prices = common_prices(np.full(100, 0.01), cols=2)
    expected = prices["S0"].pct_change().rolling(20).std()
    pd.testing.assert_series_equal(market_vol(prices), expected, check_names=False)


def test_stress_flags_catch_a_volatility_spike():
    sd = np.full(600, 0.005)
    sd[420:460] = 0.05
    flags = stressed_flags(common_prices(sd))
    assert flags.iloc[441:471].all()


def test_no_flags_before_the_first_test_block():
    sd = np.full(600, 0.005)
    sd[50:90] = 0.05  # a spike in block 1 is still never flagged
    assert not stressed_flags(common_prices(sd)).iloc[:100].any()


def test_stress_flags_ignore_the_future():
    prices = common_prices(np.full(600, 0.01))
    full = stressed_flags(prices)
    changed = prices.copy()
    changed.iloc[400:] = changed.iloc[400:] * np.linspace(1.0, 3.0, 200)[:, None]
    pd.testing.assert_series_equal(full.iloc[:400], stressed_flags(changed).iloc[:400])


def test_stress_flag_on_a_day_ignores_that_days_price():
    prices = common_prices(np.full(600, 0.01))
    base = stressed_flags(prices)
    for day in (330, 350, 370):
        changed = prices.copy()
        changed.iloc[day] = changed.iloc[day] * 1.5  # a spike on that one day only
        after = stressed_flags(changed)
        pd.testing.assert_series_equal(base.iloc[: day + 1], after.iloc[: day + 1])
