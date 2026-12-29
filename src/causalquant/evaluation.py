from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingClassifier

from causalquant.backtest import net_returns, portfolio_returns, sharpe, strategy_returns
from causalquant.models import fit_predict_proba
from causalquant.signals import zscore_positions


def bootstrap_sharpe_ci(returns, n=1000, block=20):
    # 1. Drop NaN values and convert to a 1D numpy array
    clean_returns = pd.Series(returns).dropna().to_numpy()
    target_days = len(clean_returns)

    if target_days < block:
        raise ValueError("Not enough data points for the given block size.")

    rng = np.random.default_rng(seed=42)
    max_start = target_days - block
    sharpes = []

    # 2. Repeat n times
    for _ in range(n):
        # a. Build a resampled series by picking random blocks until we have enough days
        blocks = []
        current_days = 0

        while current_days < target_days:
            start_idx = rng.integers(0, max_start + 1)
            blocks.append(clean_returns[start_idx : start_idx + block])
            current_days += block

        resampled = np.concatenate(blocks)[:target_days]

        # b. Compute the Sharpe of that resampled series (assuming 0 risk-free rate)
        std = np.std(resampled, ddof=1)
        if std == 0:
            continue
        else:
            sharpe = np.mean(resampled) / std * np.sqrt(252)

        # c. Store the Sharpe
        sharpes.append(sharpe)

    # 3. Return the 2.5th and 97.5th percentiles of the stored Sharpes
    ci_lower, ci_upper = np.percentile(sharpes, [2.5, 97.5])
    return ci_lower, ci_upper


def deflated_sharpe(sharpe_obs, n_trials, n_obs, skew=0.0, kurt=3.0, sr_std=None):
    """Probability that a per-day Sharpe is real after n_trials attempts.

    sharpe_obs and sr_std are per-day (annual Sharpe / sqrt(252)).
    sr_std is the spread of Sharpes across your trials.
    """
    sigma_sr = np.sqrt((1 - skew * sharpe_obs + ((kurt - 1) / 4) * sharpe_obs**2) / (n_obs - 1))
    if n_trials < 2:  # one attempt: nothing to correct for
        return float(norm.cdf(sharpe_obs / sigma_sr))
    if sr_std is None:
        sr_std = sigma_sr  # rough fallback when the trial Sharpes are unknown
    expected_max = sr_std * (
        (1 - np.euler_gamma) * norm.ppf(1 - 1 / n_trials)
        + np.euler_gamma * norm.ppf(1 - 1 / (n_trials * np.e))
    )
    return float(norm.cdf((sharpe_obs - expected_max) / sigma_sr))


def walk_forward(prices, positions_fn, n_splits=5):
    n = len(prices)
    split_size = n // (n_splits + 1)
    oos = []
    for i in range(n_splits):
        start = split_size * (i + 1)
        test_prices = prices.iloc[start : start + split_size]
        positions = positions_fn(test_prices)
        if isinstance(test_prices, pd.DataFrame):
            r = portfolio_returns(test_prices, positions)
        else:
            r = net_returns(test_prices, positions)
        oos.append(r)
    return pd.concat(oos)


def null_model_sharpe(prices, positions_fn, n=500, seed=0):
    rng = np.random.default_rng(seed)  # keep the generator
    p = prices.iloc[:, 0] if isinstance(prices, pd.DataFrame) else prices
    pos = positions_fn(p)
    returns = strategy_returns(p, pos)
    # 1. real strategy Sharpe
    real_sharpe = sharpe(returns)

    # 2. random ±1 Sharpe n times
    null_sharpes = []
    for _ in range(n):
        rand_pos = rng.choice([-1, 1], len(p))
        s = sharpe(strategy_returns(p, pd.Series(rand_pos, index=p.index)))
        null_sharpes.append(s)

    null_sharpes = np.array(null_sharpes)

    # 3. percentile
    percentile = (null_sharpes < real_sharpe).mean() * 100

    # 4. return
    return null_sharpes, real_sharpe, percentile


def cost_curve(prices, positions, costs=None):
    if costs is None:
        costs = [0, 5, 10, 15, 20, 30, 50, 75, 100]
    rows = []
    for bps in costs:
        c = bps / 10000  # convert bps to fraction
        # compute net returns at this cost level
        if isinstance(positions, pd.Series):
            returns = net_returns(prices, positions, c, c)
        else:
            returns = portfolio_returns(prices, positions, c, c)
        # compute Sharpe
        sharpe_value = sharpe(returns)
        # append {"cost_bps": bps, "sharpe": sharpe_value}
        rows.append({"cost_bps": bps, "sharpe": sharpe_value})
    return pd.DataFrame(rows)


GRID = sorted(product((10, 20, 30), (-1.5, -1.0, -0.5), (0.0, 0.5)))  # 18 settings


def grid_returns(prices, grid=GRID):
    """Net portfolio returns of every setting. Columns are 0..17 , same order as grid"""
    cols = {}
    for i, (w, e, x) in enumerate(grid):
        pos = prices.apply(lambda c, w=w, e=e, x=x: zscore_positions(c, window=w, entry=e, exit_=x))
        cols[i] = portfolio_returns(prices, pos)

    return pd.DataFrame(cols)


def _blocks(n, k):
    return np.linspace(0, n, k + 1).astype(int)  # block j is rows b[j]:b[j+1]


def walk_forward_fit(rets, n_blocks=6, embargo=30):
    """Expanding walk-forward. Fold i trains on blocks 0..i-1, tests on block i.

    Returns (stitched test returns, list of picked column numbers).
    """
    b = _blocks(len(rets), n_blocks)
    parts, picks = [], []
    for i in range(1, n_blocks):
        train = rets.iloc[: max(b[i] - embargo, 0)]  # last `embargo` days are ignored
        best = train.apply(sharpe).idxmax()  # ties go to the earliest column
        picks.append(best)
        parts.append(rets.iloc[b[i] : b[i + 1]][best])
    return pd.concat(parts), picks


def purged_kfold_picks(rets, n_blocks=6, embargo=30):
    """Test each block once. Training drops days within `embargo` of the test block."""
    b = _blocks(len(rets), n_blocks)
    rows = []
    for j in range(n_blocks):
        keep = np.ones(len(rets), dtype=bool)
        keep[max(b[j] - embargo, 0) : min(b[j + 1] + embargo, len(rets))] = False
        best = rets[keep].apply(sharpe).idxmax()
        rows.append({"pick": best, "test_sharpe": sharpe(rets.iloc[b[j] : b[j + 1]][best])})
    return pd.DataFrame(rows)


def pbo(rets, n_blocks=8):
    """CSCV (Bailey et al. 2014): share of splits where the in-sample winner
    ranks at or below the median out-of-sample."""
    b = _blocks(len(rets), n_blocks)
    blocks = [np.arange(b[i], b[i + 1]) for i in range(n_blocks)]
    bad = total = 0
    for ins in combinations(range(n_blocks), n_blocks // 2):
        outs = [i for i in range(n_blocks) if i not in ins]
        is_sr = rets.iloc[np.concatenate([blocks[i] for i in ins])].apply(sharpe)
        oos_sr = rets.iloc[np.concatenate([blocks[i] for i in outs])].apply(sharpe)
        omega = oos_sr.rank()[is_sr.idxmax()] / (len(oos_sr) + 1)
        bad += omega <= 0.5
        total += 1
    return bad / total


FEATURES = ["ret1", "ret5", "ret20", "vol20", "z20"]


def purged_train_index(data, dates, block_start, embargo=10):
    """Rows that are safe to train on before the test block starting at dates[block_start].

    Drops rows whose label ends on or after the test start, and the last `embargo` days.
    """
    test_start = dates[block_start]
    cutoff = dates[max(block_start - embargo, 0)]
    d = data.index.get_level_values("date")
    return (d < cutoff) & (data["t1"] < test_start).to_numpy()


def ml_walk_forward(
    data, dates, n_blocks=6, embargo=10, margin=0.05, candidates=None, shuffle_seed=None
):
    """Expanding walk-forward with a fixed boosting model. Returns 0/1 positions (dates x tickers).

    data: long table (date, ticker) with FEATURES, label, t1.
    candidates: optional True/False Series on data's index; only those rows are used (meta-labeling).
    shuffle_seed: if given, training labels are shuffled (the no-signal control).
    """
    b = _blocks(len(dates), n_blocks)
    tickers = data.index.get_level_values("ticker").unique()
    positions = pd.DataFrame(0.0, index=dates, columns=tickers)
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    d = data.index.get_level_values("date")
    usable = data[FEATURES].notna().all(axis=1).to_numpy()
    if candidates is not None:
        usable = usable & candidates.reindex(data.index).fillna(False).to_numpy(dtype=bool)
    has_label = data["label"].notna().to_numpy()
    for i in range(1, n_blocks):
        train = purged_train_index(data, dates, b[i], embargo) & usable & has_label
        test = (d >= dates[b[i]]) & (d <= dates[b[i + 1] - 1]) & usable
        y = data.loc[train, "label"].to_numpy()
        if len(np.unique(y)) < 2 or not test.any():
            continue  # nothing to learn from: stay flat
        if rng is not None:
            y = rng.permutation(y)
        model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=0
        )
        model.fit(data.loc[train, FEATURES], y)
        p = model.predict_proba(data.loc[test, FEATURES])[:, 1]
        for date, tick in data.loc[test].index[p > y.mean() + margin]:
            positions.at[date, tick] = 1.0
    return positions


def seq_walk_forward(
    data,
    windows,
    dates,
    kind,
    n_blocks=6,
    embargo=10,
    margin=0.05,
    seed=0,
    shuffle_seed=None,
    epochs=20,
):
    """Same folds, purge and trading rule as ml_walk_forward, but a net reads the windows.

    windows: array (len(data), 20, 2), rows in the same order as data. Rows with a NaN
    window are never trained on and never held.
    """
    if len(windows) != len(data):
        raise ValueError("windows and data must have the same rows")
    b = _blocks(len(dates), n_blocks)
    tickers = data.index.get_level_values("ticker").unique()
    positions = pd.DataFrame(0.0, index=dates, columns=tickers)
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    d = data.index.get_level_values("date")
    ok = ~np.isnan(windows).any(axis=(1, 2))
    has_label = data["label"].notna().to_numpy()
    for i in range(1, n_blocks):
        train = purged_train_index(data, dates, b[i], embargo) & ok & has_label
        test = (d >= dates[b[i]]) & (d <= dates[b[i + 1] - 1]) & ok
        y = data.loc[train, "label"].to_numpy()
        if len(np.unique(y)) < 2 or not test.any():
            continue  # nothing to learn from: stay flat
        if rng is not None:
            y = rng.permutation(y)
        p = fit_predict_proba(kind, windows[train], y, windows[test], seed=seed, epochs=epochs)
        for date, tick in data.loc[test].index[p > y.mean() + margin]:
            positions.at[date, tick] = 1.0
    return positions


def exposure(positions, start=None):
    """(share of stock-days held, share of days with at least one position)."""
    held = (positions.loc[start:] if start is not None else positions).to_numpy() > 0
    return float(held.mean()), float(held.any(axis=1).mean())


def conformal_sets(p_cal1, y_cal, p_test1, alpha=0.10):
    """Class-conditional (Mondrian) split conformal for a 0/1 label.

    Returns (in0, in1): boolean arrays saying whether class 0 / class 1 is in each test
    row's prediction set. A class with too few calibration rows is always in the set.
    """
    p_cal1, y_cal, p_test1 = (np.asarray(a) for a in (p_cal1, y_cal, p_test1))
    out = []
    for c in (0, 1):
        p_cal_c = p_cal1 if c == 1 else 1 - p_cal1
        p_test_c = p_test1 if c == 1 else 1 - p_test1
        scores = np.sort(1 - p_cal_c[y_cal == c])
        k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
        qhat = scores[k - 1] if 1 <= k <= len(scores) else np.inf
        out.append((1 - p_test_c) <= qhat)
    return out[0], out[1]


def fit_cal_masks(data, train_mask, cal_frac=0.25, embargo=10):
    """Split purged training rows by time into fit rows and calibration rows.

    Calibration = the latest `cal_frac` of the training dates. Fit rows stop `embargo`
    training dates before that, and their labels must end before calibration starts.
    """
    d = data.index.get_level_values("date")
    train_dates = np.unique(d[train_mask].to_numpy())
    if len(train_dates) < 2:
        empty = np.zeros(len(data), dtype=bool)
        return empty, empty
    k = min(max(int(len(train_dates) * (1 - cal_frac)), 1), len(train_dates) - 1)
    cal_start = pd.Timestamp(train_dates[k])
    fit_cut = pd.Timestamp(train_dates[max(k - embargo, 0)])
    fit = train_mask & np.asarray(d < fit_cut) & (data["t1"] < cal_start).to_numpy()
    cal = train_mask & np.asarray(d >= cal_start)
    return fit, cal


def conformal_walk_forward(
    data,
    dates,
    n_blocks=6,
    embargo=10,
    alpha=0.10,
    cal_frac=0.25,
    margin=0.05,
    use_conformal=True,
    shuffle_seed=None,
):
    """Like ml_walk_forward, but the model is fitted on the early part of the purged
    training rows. With use_conformal=True a stock is held only if its prediction set is {1};
    with False the v5 rule (base rate + margin) is used instead (the control arm).

    Returns (positions, coverage table). Coverage uses the TRUE labels of the test rows.
    """
    b = _blocks(len(dates), n_blocks)
    tickers = data.index.get_level_values("ticker").unique()
    positions = pd.DataFrame(0.0, index=dates, columns=tickers)
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    d = data.index.get_level_values("date")
    usable = data[FEATURES].notna().all(axis=1).to_numpy()
    true_label = data["label"].to_numpy()
    has_label = ~np.isnan(true_label)
    x = data[FEATURES]
    rows = []
    for i in range(1, n_blocks):
        train = purged_train_index(data, dates, b[i], embargo) & usable & has_label
        test = np.asarray((d >= dates[b[i]]) & (d <= dates[b[i + 1] - 1])) & usable
        lab = true_label.copy()
        if rng is not None:
            lab[train] = rng.permutation(lab[train])
        fit, cal = fit_cal_masks(data, train, cal_frac, embargo)
        if not test.any() or len(np.unique(lab[fit])) < 2:
            continue  # nothing to learn from: stay flat
        model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=0
        )
        model.fit(x[fit], lab[fit])
        p_test = model.predict_proba(x[test])[:, 1]
        if use_conformal:
            p_cal = model.predict_proba(x[cal])[:, 1]
            in0, in1 = conformal_sets(p_cal, lab[cal], p_test, alpha)
            hold = in1 & ~in0
            y_t = true_label[test]
            m0, m1 = y_t == 0, y_t == 1
            rows.append(
                {
                    "fold": i,
                    "n_cal": int(cal.sum()),
                    "n0": int(m0.sum()),
                    "n1": int(m1.sum()),
                    "cov0": in0[m0].mean() if m0.any() else np.nan,
                    "cov1": in1[m1].mean() if m1.any() else np.nan,
                    "share_held": float(hold.mean()),
                }
            )
        else:
            hold = p_test > lab[fit].mean() + margin
        for date, tick in data.index[test][hold]:
            positions.at[date, tick] = 1.0
    cols = ["fold", "n_cal", "n0", "n1", "cov0", "cov1", "share_held"]
    return positions, pd.DataFrame(rows, columns=cols)


def regime_sharpes(returns, stressed):
    """(calm Sharpe, stressed Sharpe, n calm days, n stressed days). Descriptive only:
    the days are not contiguous, but the usual sqrt(252) is still used."""
    flag = stressed.reindex(returns.index).fillna(False).astype(bool)
    calm, stress = returns[~flag], returns[flag]
    s_calm = sharpe(calm) if len(calm) > 1 else float("nan")
    s_stress = sharpe(stress) if len(stress) > 1 else float("nan")
    return s_calm, s_stress, len(calm), len(stress)


def flat_when_stressed(positions, stressed):
    """Zero the position decided at the close of day t if the NEXT day is stressed.

    The flag for day t+1 comes from vol up to the close of day t, so this is known at t.
    """
    next_day = stressed.shift(-1, fill_value=False)
    return positions.mul(~next_day, axis=0)


def reality_check(excess, n_boot=2000, block=20, seed=0):
    """White (2000) Reality Check. excess: DataFrame, days x strategies, of
    strategy return minus benchmark return. Circular block bootstrap."""
    x = excess.to_numpy(dtype=float)
    n = len(x)
    means = x.mean(axis=0)
    stat = float(np.sqrt(n) * means.max())
    centred = x - means
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        boot[b] = np.sqrt(n) * centred[idx].mean(axis=0).max()
    return {
        "statistic": stat,
        "p_value": float((boot >= stat).mean()),
        "best": str(excess.columns[int(means.argmax())]),
        "best_mean": float(means.max()),
    }


def holdout_positions(
    data,
    dates,
    train,
    test,
    kind,
    windows=None,
    seed=0,
    shuffle_seed=None,
    margin=0.05,
    alpha=0.10,
    cal_frac=0.25,
    embargo=10,
    epochs=20,
):
    """Fit ONCE on the train rows, then hold stocks on the test rows (no retraining).

    kind: "gbm" (Part 8 rule), "conformal" (Part 10 rule), "lstm" or "tcn" (Part 9 rule).
    train and test are boolean masks over data's rows. Returns 0/1 positions (dates x tickers).
    """
    tickers = data.index.get_level_values("ticker").unique()
    positions = pd.DataFrame(0.0, index=dates, columns=tickers)
    label = data["label"].to_numpy()
    ok = data[FEATURES].notna().all(axis=1).to_numpy()
    if kind in ("lstm", "tcn"):
        if windows is None:
            raise ValueError("the nets need windows")
        ok = ok & ~np.isnan(windows).any(axis=(1, 2))
    train = np.asarray(train) & ok & ~np.isnan(label)
    test = np.asarray(test) & ok
    lab = label.copy()
    if shuffle_seed is not None:
        lab[train] = np.random.default_rng(shuffle_seed).permutation(lab[train])
    if not test.any() or len(np.unique(lab[train])) < 2:
        return positions  # nothing to learn from: stay flat
    x = data[FEATURES]

    def boosting():
        return GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=0
        )

    if kind == "conformal":
        fit, cal = fit_cal_masks(data, train, cal_frac, embargo)
        if len(np.unique(lab[fit])) < 2:
            return positions
        model = boosting().fit(x[fit], lab[fit])
        p_cal = model.predict_proba(x[cal])[:, 1]
        p_test = model.predict_proba(x[test])[:, 1]
        in0, in1 = conformal_sets(p_cal, lab[cal], p_test, alpha)
        hold = in1 & ~in0
    elif kind == "gbm":
        model = boosting().fit(x[train], lab[train])
        hold = model.predict_proba(x[test])[:, 1] > lab[train].mean() + margin
    else:
        p = fit_predict_proba(
            kind, windows[train], lab[train], windows[test], seed=seed, epochs=epochs
        )
        hold = p > lab[train].mean() + margin
    for date, tick in data.index[test][hold]:
        positions.at[date, tick] = 1.0
    return positions
