import numpy as np
import pandas as pd
import pytest

from causalquant.backtest import portfolio_returns
from causalquant.evaluation import (
    FEATURES,
    GRID,
    bootstrap_sharpe_ci,
    conformal_sets,
    conformal_walk_forward,
    cost_curve,
    deflated_sharpe,
    exposure,
    fit_cal_masks,
    flat_when_stressed,
    grid_returns,
    holdout_positions,
    ml_walk_forward,
    null_model_sharpe,
    pbo,
    purged_kfold_picks,
    purged_train_index,
    reality_check,
    regime_sharpes,
    seq_walk_forward,
    walk_forward,
    walk_forward_fit,
)
from causalquant.signals import zscore_positions


def test_bootstrap_ci_contains_true_sharpe():
    # make 1500 returns with a known positive drift
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.01, 1500))
    true_sharpe = r.mean() / r.std() * 252**0.5
    lo, hi = bootstrap_sharpe_ci(r)
    assert lo < true_sharpe < hi


def test_dsr_penalises_more_trials():
    dsr_1 = deflated_sharpe(0.05, n_trials=1, n_obs=1000)
    dsr_100 = deflated_sharpe(0.05, n_trials=100, n_obs=1000)
    assert dsr_1 > dsr_100


def test_dsr_returns_probability():
    p = deflated_sharpe(0.05, n_trials=10, n_obs=1000)
    assert 0 <= p <= 1


positions_fn = lambda p: pd.Series(1.0, index=p.index)


def test_walk_forward_length():
    price = pd.Series(100 * (1 + pd.Series(np.random.normal(0, 0.01, 500))).cumprod().values)
    positions_fn = lambda p: pd.Series(1.0, index=p.index)
    result = walk_forward(price, positions_fn, n_splits=5)
    assert len(result) > 0
    assert len(result) < len(price)


def test_null_model_percentile_in_range():
    prices = pd.Series(
        100 * (1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 500))).cumprod().values,
        index=pd.date_range("2020-01-01", periods=500, freq="B"),
    )
    positions_fn = lambda p: pd.Series(1.0, index=p.index)
    _, _, pct = null_model_sharpe(prices, positions_fn, n=100)
    assert 0 <= pct <= 100


def test_cost_curve_decreases():
    prices = pd.Series(
        100 * (1 + pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 500))).cumprod().values,
        index=pd.date_range("2020-01-01", periods=500, freq="B"),
    )
    positions = pd.Series(1.0, index=prices.index)
    df = cost_curve(prices, positions, costs=[0, 10, 50])
    assert df["sharpe"].iloc[0] > df["sharpe"].iloc[-1]


def make_rets(n=600, cols=18, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (n, cols)))


def test_grid_returns_matches_direct_run():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    prices = pd.DataFrame(
        100 * (1 + rng.normal(0, 0.01, (300, 3))).cumprod(axis=0),
        index=idx,
        columns=["A", "B", "C"],
    )
    g = grid_returns(prices)
    assert g.shape[1] == 18
    i = GRID.index((20, -1.0, 0.0))
    pos = prices.apply(lambda c: zscore_positions(c, window=20, entry=-1.0, exit_=0.0))
    pd.testing.assert_series_equal(g[i], portfolio_returns(prices, pos), check_names=False)


def test_walk_forward_fit_stitches_five_test_blocks():
    rets = make_rets()
    stitched, picks = walk_forward_fit(rets)
    b = np.linspace(0, len(rets), 7).astype(int)
    assert len(picks) == 5
    assert len(stitched) == len(rets) - b[1]
    assert stitched.index[0] == b[1]


def test_walk_forward_picks_ignore_the_future():
    rets = make_rets()
    _, picks = walk_forward_fit(rets)
    b = np.linspace(0, len(rets), 7).astype(int)
    changed = rets.copy()
    changed.iloc[b[3] :, 4] = 0.05  # rewrite the future of folds 1-3
    _, picks2 = walk_forward_fit(changed)
    assert picks[:3] == picks2[:3]


def test_ties_go_to_the_earliest_setting():
    rets = pd.DataFrame(0.0, index=range(600), columns=range(18))
    _, picks = walk_forward_fit(rets)
    assert picks == [0, 0, 0, 0, 0]


def test_purged_kfold_drops_the_embargo_zone():
    rets = make_rets(seed=3)
    rets[5] = 0.0
    b = np.linspace(0, len(rets), 7).astype(int)
    rets.iloc[b[1] : b[1] + 30, 5] = 0.05  # spike just after block 0
    picks = purged_kfold_picks(rets)
    assert picks["pick"].iloc[0] != 5  # spike is inside the embargo: hidden
    assert picks["pick"].iloc[3] == 5  # for fold 3 the spike is ordinary training data


def test_pbo_is_zero_when_one_setting_is_truly_better():
    rets = make_rets(n=800)
    rets[0] += 0.003
    assert pbo(rets) == 0.0


def test_pbo_is_near_half_on_pure_noise():
    assert 0.2 < pbo(make_rets(n=800)) < 0.8


def test_null_model_is_reproducible():
    prices = pd.Series(
        100 * (1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))).cumprod().values,
        index=pd.date_range("2020-01-01", periods=300, freq="B"),
    )
    fn = lambda p: pd.Series(1.0, index=p.index)
    a, _, _ = null_model_sharpe(prices, fn, n=50)
    b, _, _ = null_model_sharpe(prices, fn, n=50)
    assert (a == b).all()


def make_ml_data(days=300, tickers=4, seed=0, signal=True):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=days)
    idx = pd.MultiIndex.from_product(
        [dates, [f"S{i}" for i in range(tickers)]], names=["date", "ticker"]
    )
    data = pd.DataFrame(rng.normal(size=(len(idx), 5)), index=idx, columns=FEATURES)
    if signal:
        data["label"] = (data["ret1"] + rng.normal(0, 0.5, len(idx)) > 0).astype(float)
    else:
        data["label"] = rng.integers(0, 2, len(idx)).astype(float)
    day_no = np.repeat(np.arange(days), tickers)
    data["t1"] = dates[np.minimum(day_no + 3, days - 1)]
    return data, dates


def blocks_of(dates):
    return np.linspace(0, len(dates), 7).astype(int)


def edge_gap(data, dates, pos):
    """Mean ret1 on held rows minus not-held rows, test period only."""
    held = (pos.stack().reindex(data.index) == 1).to_numpy()
    live = data.index.get_level_values("date") >= dates[blocks_of(dates)[1]]
    r = data["ret1"]
    return r[live & held].mean() - r[live & ~held].mean()


def test_purge_drops_labels_that_reach_the_test_block():
    data, dates = make_ml_data()
    b = blocks_of(dates)
    keep = purged_train_index(data, dates, b[3], embargo=10)
    kept = data[keep]
    d = data.index.get_level_values("date")
    assert keep.sum() > 0
    assert keep.sum() < (d < dates[b[3]]).sum()  # something was removed
    assert (kept["t1"] < dates[b[3]]).all()
    assert (kept.index.get_level_values("date") < dates[b[3] - 10]).all()


def test_no_positions_before_the_first_test_block():
    data, dates = make_ml_data()
    pos = ml_walk_forward(data, dates)
    assert (pos.loc[: dates[blocks_of(dates)[1] - 1]] == 0).all().all()
    assert (pos.to_numpy() == 1).any()


def test_ml_positions_ignore_the_future():
    data, dates = make_ml_data()
    b = blocks_of(dates)
    pos = ml_walk_forward(data, dates)
    changed = data.copy()
    late = changed.index.get_level_values("date") >= dates[b[4]]
    rng = np.random.default_rng(5)
    changed.loc[late, FEATURES] = rng.normal(size=(late.sum(), 5))
    changed.loc[late, "label"] = rng.integers(0, 2, late.sum()).astype(float)
    pos2 = ml_walk_forward(changed, dates)
    cut = dates[b[4] - 1]
    pd.testing.assert_frame_equal(pos.loc[:cut], pos2.loc[:cut])


def test_model_finds_a_planted_signal():
    data, dates = make_ml_data()
    assert edge_gap(data, dates, ml_walk_forward(data, dates)) > 0.5


def test_shuffled_labels_kill_the_signal():
    data, dates = make_ml_data()
    pos = ml_walk_forward(data, dates, shuffle_seed=0)
    assert abs(edge_gap(data, dates, pos)) < 0.3


def test_shuffled_run_is_reproducible():
    data, dates = make_ml_data()
    a = ml_walk_forward(data, dates, shuffle_seed=3)
    b = ml_walk_forward(data, dates, shuffle_seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_one_class_training_stays_flat():
    data, dates = make_ml_data()
    data["label"] = 0.0
    assert (ml_walk_forward(data, dates) == 0).all().all()


def test_no_candidates_means_no_positions():
    data, dates = make_ml_data()
    none = pd.Series(False, index=data.index)
    assert (ml_walk_forward(data, dates, candidates=none) == 0).all().all()


def make_seq_data(days=300, tickers=4, seed=0):
    data, dates = make_ml_data(days, tickers, seed)
    rng = np.random.default_rng(seed + 1)
    windows = rng.normal(size=(len(data), 20, 2))
    data["ret1"] = windows[:, -1, 0]
    data["label"] = (data["ret1"] + rng.normal(0, 0.5, len(data)) > 0).astype(float)
    return data, windows, dates


def safe_gap(data, dates, pos):
    gap = edge_gap(data, dates, pos)
    return 0.0 if np.isnan(gap) else gap  # no positions at all counts as no edge


@pytest.mark.parametrize("kind", ["lstm", "tcn"])
def test_nets_find_a_planted_signal_in_the_walk_forward(kind):
    data, windows, dates = make_seq_data(days=600, tickers=8)
    pos = seq_walk_forward(data, windows, dates, kind, epochs=40)
    assert (pos.loc[: dates[blocks_of(dates)[1] - 1]] == 0).all().all()
    assert edge_gap(data, dates, pos) > 0.3


def test_shuffled_labels_kill_the_net_signal():
    data, windows, dates = make_seq_data(days=600, tickers=8)
    pos = seq_walk_forward(data, windows, dates, "tcn", shuffle_seed=0, epochs=10)
    assert abs(safe_gap(data, dates, pos)) < 0.3


def test_seq_positions_ignore_the_future():
    data, windows, dates = make_seq_data()
    b = blocks_of(dates)
    pos = seq_walk_forward(data, windows, dates, "tcn", epochs=3)
    late = data.index.get_level_values("date") >= dates[b[4]]
    rng = np.random.default_rng(9)
    w2, d2 = windows.copy(), data.copy()
    w2[late] = rng.normal(size=(late.sum(), 20, 2))
    d2.loc[late, "label"] = rng.integers(0, 2, late.sum()).astype(float)
    pos2 = seq_walk_forward(d2, w2, dates, "tcn", epochs=3)
    pd.testing.assert_frame_equal(pos.loc[: dates[b[4] - 1]], pos2.loc[: dates[b[4] - 1]])


def test_seq_run_is_reproducible():
    data, windows, dates = make_seq_data()
    a = seq_walk_forward(data, windows, dates, "tcn", shuffle_seed=3, epochs=3)
    b = seq_walk_forward(data, windows, dates, "tcn", shuffle_seed=3, epochs=3)
    pd.testing.assert_frame_equal(a, b)


def test_seq_one_class_training_stays_flat():
    data, windows, dates = make_seq_data()
    data["label"] = 0.0
    assert (seq_walk_forward(data, windows, dates, "tcn", epochs=3) == 0).all().all()


def test_nan_windows_are_never_held():
    data, windows, dates = make_seq_data()
    windows[:60] = np.nan  # first 15 days of every stock are incomplete
    pos = seq_walk_forward(data, windows, dates, "tcn", epochs=3)
    assert (pos.iloc[:15] == 0).all().all()


def test_exposure_hand_example():
    pos = pd.DataFrame({"A": [1.0, 0.0, 1.0, 0.0], "B": [0.0, 0.0, 1.0, 0.0]})
    assert exposure(pos) == (0.375, 0.5)
    assert exposure(pos, start=2) == (0.5, 0.5)


def test_conformal_sets_hand_example():
    in0, in1 = conformal_sets([0.75, 0.5, 0.5, 0.25], [1, 1, 0, 0], [0.875, 0.5, 0.125], alpha=0.5)
    assert in1.tolist() == [True, True, False]
    assert in0.tolist() == [False, True, True]


def test_conformal_never_claims_with_too_few_calibration_rows():
    in0, in1 = conformal_sets([0.9, 0.8], [1, 1], [0.99, 0.5, 0.01], alpha=0.10)
    assert in0.all() and in1.all()  # class 0 has no rows, class 1 has 2 (needs 3)


def test_conformal_coverage_holds_on_exchangeable_data():
    rng = np.random.default_rng(0)

    def draw(n):
        p = rng.uniform(0, 1, n)
        return p, (rng.uniform(0, 1, n) < p).astype(int)

    p_cal, y_cal = draw(4000)
    p_test, y_test = draw(40000)
    in0, in1 = conformal_sets(p_cal, y_cal, p_test, alpha=0.10)
    assert 0.87 < in0[y_test == 0].mean() < 0.94
    assert 0.87 < in1[y_test == 1].mean() < 0.94


def test_fit_and_calibration_rows_are_separated():
    data, dates = make_ml_data(days=600, tickers=4)
    b = blocks_of(dates)
    train = purged_train_index(data, dates, b[3], embargo=10)
    fit, cal = fit_cal_masks(data, train, cal_frac=0.25, embargo=10)
    d = data.index.get_level_values("date")
    assert fit.sum() > 0 and cal.sum() > 0
    assert not (fit & cal).any()
    cal_start = d[cal].min()
    assert (data["t1"][fit] < cal_start).all()
    assert d[fit].max() < cal_start


def test_conformal_finds_a_planted_signal():
    data, dates = make_ml_data(days=600, tickers=8)
    pos, _ = conformal_walk_forward(data, dates)
    assert (pos.loc[: dates[blocks_of(dates)[1] - 1]] == 0).all().all()
    assert (pos.to_numpy() == 1).any()
    assert edge_gap(data, dates, pos) > 0.5


def test_conformal_positions_ignore_the_future():
    data, dates = make_ml_data(days=600, tickers=4)
    b = blocks_of(dates)
    pos, _ = conformal_walk_forward(data, dates)
    changed = data.copy()
    late = changed.index.get_level_values("date") >= dates[b[4]]
    rng = np.random.default_rng(5)
    changed.loc[late, FEATURES] = rng.normal(size=(late.sum(), 5))
    changed.loc[late, "label"] = rng.integers(0, 2, late.sum()).astype(float)
    pos2, _ = conformal_walk_forward(changed, dates)
    cut = dates[b[4] - 1]
    pd.testing.assert_frame_equal(pos.loc[:cut], pos2.loc[:cut])


def test_conformal_run_is_reproducible():
    data, dates = make_ml_data(days=600, tickers=4)
    a, _ = conformal_walk_forward(data, dates, shuffle_seed=3)
    b, _ = conformal_walk_forward(data, dates, shuffle_seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_conformal_coverage_is_near_target_on_exchangeable_rows():
    data, dates = make_ml_data(days=600, tickers=8)
    _, cov = conformal_walk_forward(data, dates)
    assert len(cov) == 5
    assert 0.85 < cov["cov0"].mean() < 0.95
    assert 0.85 < cov["cov1"].mean() < 0.95


def test_control_arm_without_conformal_trades_the_signal():
    data, dates = make_ml_data(days=600, tickers=8)
    pos, cov = conformal_walk_forward(data, dates, use_conformal=False)
    assert cov.empty
    assert edge_gap(data, dates, pos) > 0.5


def test_conformal_one_class_training_stays_flat():
    data, dates = make_ml_data(days=600, tickers=4)
    data["label"] = 0.0
    pos, _ = conformal_walk_forward(data, dates)
    assert (pos == 0).all().all()


def test_conformal_shuffled_labels_kill_the_signal():
    data, dates = make_ml_data(days=600, tickers=8)
    pos, _ = conformal_walk_forward(data, dates, shuffle_seed=0)
    assert abs(safe_gap(data, dates, pos)) < 0.3


def test_regime_sharpes_hand_example():
    idx = pd.date_range("2024-01-01", periods=6, freq="B")
    r = pd.Series([0.01, 0.02, 0.03, -0.01, -0.02, -0.03], index=idx)
    flag = pd.Series([False, False, False, True, True, True], index=idx)
    calm, stress, n_calm, n_stress = regime_sharpes(r, flag)
    assert round(calm, 2) == round(2 * 252**0.5, 2)
    assert round(stress, 2) == round(-2 * 252**0.5, 2)
    assert (n_calm, n_stress) == (3, 3)


def test_flat_when_stressed_hand_example():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    pos = pd.DataFrame({"A": 1.0, "B": 1.0}, index=idx)
    flag = pd.Series([False, False, False, True, True], index=idx)
    out = flat_when_stressed(pos, flag)
    assert out["A"].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
    assert out["B"].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]


def test_flat_when_stressed_without_flags_changes_nothing():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    pos = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0, 1.0]}, index=idx)
    out = flat_when_stressed(pos, pd.Series(False, index=idx))
    pd.testing.assert_frame_equal(out, pos)


def test_reality_check_finds_a_planted_strategy():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(0, 0.01, (600, 8)))
    x[3] += 0.004
    out = reality_check(x, n_boot=300)
    assert out["p_value"] < 0.05
    assert out["best"] == "3"


def test_reality_check_cannot_reject_when_every_strategy_loses():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(-0.01, 0.01, (500, 6)))
    assert reality_check(x, n_boot=300)["p_value"] > 0.9


def test_reality_check_rarely_rejects_pure_noise():
    hits = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = pd.DataFrame(rng.normal(0, 0.01, (400, 10)))
        hits += reality_check(x, n_boot=200)["p_value"] < 0.05
    assert hits <= 5


def test_reality_check_is_reproducible():
    x = pd.DataFrame(np.random.default_rng(2).normal(0, 0.01, (300, 5)))
    assert reality_check(x, n_boot=100, seed=4) == reality_check(x, n_boot=100, seed=4)


def holdout_masks(data, dates, split=400):
    d = data.index.get_level_values("date")
    train = np.asarray(d < dates[split]) & (data["t1"] < dates[split]).to_numpy()
    return train, np.asarray(d >= dates[split])


def holdout_gap(data, pos, test):
    held = (pos.stack().reindex(data.index) == 1).to_numpy()
    r = data["ret1"]
    gap = r[test & held].mean() - r[test & ~held].mean()
    return 0.0 if np.isnan(gap) else gap  # no positions at all counts as no edge


@pytest.mark.parametrize("kind", ["gbm", "conformal"])
def test_holdout_finds_a_planted_signal_tabular(kind):
    data, dates = make_ml_data(days=600, tickers=8)
    train, test = holdout_masks(data, dates)
    pos = holdout_positions(data, dates, train, test, kind)
    assert (pos.loc[: dates[399]] == 0).all().all()
    assert holdout_gap(data, pos, test) > 0.5


@pytest.mark.parametrize("kind", ["lstm", "tcn"])
def test_holdout_finds_a_planted_signal_nets(kind):
    data, windows, dates = make_seq_data(days=600, tickers=8)
    train, test = holdout_masks(data, dates)
    pos = holdout_positions(data, dates, train, test, kind, windows=windows, epochs=40)
    assert (pos.loc[: dates[399]] == 0).all().all()
    assert holdout_gap(data, pos, test) > 0.3


def test_holdout_never_reads_test_labels():
    data, dates = make_ml_data(days=600, tickers=4)
    train, test = holdout_masks(data, dates)
    base = holdout_positions(data, dates, train, test, "conformal")
    changed = data.copy()
    changed.loc[test, "label"] = np.random.default_rng(5).integers(0, 2, test.sum()).astype(float)
    pd.testing.assert_frame_equal(base, holdout_positions(changed, dates, train, test, "conformal"))


def test_holdout_shuffled_labels_kill_the_signal():
    data, dates = make_ml_data(days=600, tickers=8)
    train, test = holdout_masks(data, dates)
    pos = holdout_positions(data, dates, train, test, "gbm", shuffle_seed=0)
    assert abs(holdout_gap(data, pos, test)) < 0.3


def test_holdout_one_class_training_stays_flat():
    data, dates = make_ml_data(days=600, tickers=4)
    data["label"] = 0.0
    train, test = holdout_masks(data, dates)
    assert (holdout_positions(data, dates, train, test, "gbm") == 0).all().all()


def test_holdout_run_is_reproducible():
    data, dates = make_ml_data(days=600, tickers=4)
    train, test = holdout_masks(data, dates)
    a = holdout_positions(data, dates, train, test, "gbm", shuffle_seed=3)
    b = holdout_positions(data, dates, train, test, "gbm", shuffle_seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_purge_uses_the_label_end_date_not_just_the_embargo():
    data, dates = make_ml_data(days=600, tickers=4)
    b = blocks_of(dates)
    data["t1"] = dates[-1]  # every label ends after the test start: all must be dropped
    keep = purged_train_index(data, dates, b[3], embargo=0)
    assert keep.sum() == 0


def test_purge_keeps_labels_that_end_before_the_test_block():
    data, dates = make_ml_data(days=600, tickers=4)
    b = blocks_of(dates)
    data["t1"] = dates[0]  # every label ends long before the test block
    keep = purged_train_index(data, dates, b[3], embargo=0)
    d = data.index.get_level_values("date")
    assert keep.sum() == (d < dates[b[3]]).sum()


def test_walk_forward_fit_training_never_includes_the_test_block():
    rets = make_rets()  # 600 days, 18 settings
    b = np.linspace(0, len(rets), 7).astype(int)
    _, base = walk_forward_fit(rets)
    target = 0 if base[0] != 0 else 1  # a column fold 1 does not pick on its own
    planted = rets.copy()
    planted.iloc[b[1] : b[1] + 5, :] = -0.5  # the first 5 test days: every column crashes...
    planted.iloc[b[1] : b[1] + 5, target] = 0.5  # ...except the target, which soars
    _, picks = walk_forward_fit(planted)
    assert picks[0] == base[0]  # fold 1 trains on earlier days only, so nothing can change
