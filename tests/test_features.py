import numpy as np
import pandas as pd
import pytest

from causalquant.features import make_features, make_windows, triple_barrier, vol20


def wide_prices(days=200, cols=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03", periods=days, freq="B")
    walk = 100 * (1 + rng.normal(0, 0.01, (days, cols))).cumprod(axis=0)
    return pd.DataFrame(walk, index=idx, columns=list("ABC")[:cols])


def up_to(df, date):
    return df[df.index.get_level_values("date") <= date].reset_index()


def test_feature_table_shape_and_columns():
    prices = wide_prices()
    f = make_features(prices)
    assert list(f.columns) == ["ret1", "ret5", "ret20", "vol20", "z20"]
    assert len(f) == 200 * 3
    assert f.index.names == ["date", "ticker"]


def test_features_are_causal():
    prices = wide_prices()
    full = make_features(prices)
    for t in [40, 100, 150]:
        chopped = make_features(prices.iloc[: t + 1])
        pd.testing.assert_frame_equal(up_to(full, prices.index[t]), chopped.reset_index())


def test_leaky_feature_is_caught():
    prices = wide_prices()

    def leaky(p):
        return p.pct_change().shift(-1)  # looks at tomorrow on purpose

    full = leaky(prices)
    for t in [40, 100, 150]:
        with pytest.raises(AssertionError):
            pd.testing.assert_frame_equal(full.iloc[: t + 1], leaky(prices.iloc[: t + 1]))


def test_triple_barrier_hand_example():
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    prices = pd.DataFrame({"A": [100.0, 104.0, 99.0, 100.0, 100.0, 100.0]}, index=dates)
    vol = pd.DataFrame(0.02, index=dates, columns=["A"])
    out = triple_barrier(prices, vol, horizon=3, mult=1.5)
    assert out["label"].iloc[:3].tolist() == [1.0, 0.0, 0.0]
    assert out["label"].iloc[3:].isna().all()
    assert list(out["t1"].iloc[:3]) == [dates[1], dates[2], dates[5]]


def test_label_never_looks_past_its_horizon():
    prices = wide_prices()
    out = triple_barrier(prices, vol20(prices), horizon=10).dropna()
    days = prices.index
    gap = [days.get_loc(t1) - days.get_loc(d) for (d, _), t1 in out["t1"].items()]
    assert 1 <= min(gap) and max(gap) <= 10


def test_label_ignores_prices_after_its_t1():
    prices = wide_prices()
    vol = vol20(prices)
    out = triple_barrier(prices, vol).dropna()
    date, tick = out.index[100]
    t1 = out.loc[(date, tick), "t1"]
    changed = prices.copy()
    changed.loc[changed.index > t1, tick] = 1e6  # rewrite the future after t1
    out2 = triple_barrier(changed, vol)
    assert out2.loc[(date, tick), "label"] == out.loc[(date, tick), "label"]


def test_windows_shape():
    assert make_windows(wide_prices()).shape == (200 * 3, 20, 2)


def test_windows_last_step_matches_features():
    prices = wide_prices()
    f, w = make_features(prices), make_windows(prices)
    np.testing.assert_allclose(w[:, -1, 0], f["ret1"].to_numpy())
    np.testing.assert_allclose(w[:, -1, 1], f["vol20"].to_numpy())


def test_windows_hold_the_right_days():
    prices = wide_prices()
    w = make_windows(prices).reshape(200, 3, 20, 2)
    r = prices.pct_change().to_numpy()
    np.testing.assert_allclose(w[50, 1, :, 0], r[31:51, 1])  # days 31..50, ticker 1


def test_windows_are_causal():
    prices = wide_prices()
    full = make_windows(prices).reshape(200, 3, 20, 2)
    for t in [40, 100, 150]:
        chopped = make_windows(prices.iloc[: t + 1]).reshape(t + 1, 3, 20, 2)
        np.testing.assert_allclose(full[: t + 1], chopped)


def test_first_complete_window_is_day_39():
    w = make_windows(wide_prices()).reshape(200, 3, 20, 2)
    complete = ~np.isnan(w).any(axis=(2, 3))
    assert not complete[:39].any()
    assert complete[39:].all()
