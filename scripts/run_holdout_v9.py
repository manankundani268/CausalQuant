import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from causalquant.backtest import max_drawdown, portfolio_returns, sharpe
from causalquant.config import load_config
from causalquant.data.store import file_hash, load_prices
from causalquant.evaluation import bootstrap_sharpe_ci, exposure, holdout_positions
from causalquant.features import make_features, make_windows, triple_barrier, vol20
from causalquant.reproduce import join_prices
from causalquant.signals import zscore_positions

CONFIG = "configs/universe_v2.yaml"
HOLDOUT_MANIFEST = "manifests/prices_holdout_2026.yaml"
LEDGER = Path("ledger/trials.csv")
OUT = Path("ledger/holdout_v9_output.txt")
TRAIN_END = pd.Timestamp("2025-12-30")
TEST_START = pd.Timestamp("2025-12-31")
EVAL_START = "2026-01-01"
SMOKE = "--smoke" in sys.argv
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
SHUFFLES = {"gbm": 50, "conformal": 50, "lstm": 20, "tcn": 20}
EPOCHS = 1 if SMOKE else 20


def load_real():
    if date.today() < date(2027, 1, 1):
        raise SystemExit("The holdout cannot run before 2027-01-01.")
    cfg = load_config(CONFIG)["data"]
    for manifest_path in (cfg["manifest"], HOLDOUT_MANIFEST):
        m = load_config(manifest_path)
        if file_hash(m["file"]) != m["sha256"]:
            raise SystemExit(f"MISMATCH: {m['file']} does not match {manifest_path}.")
    v2 = load_prices(cfg["file"])
    holdout = load_prices(load_config(HOLDOUT_MANIFEST)["file"])
    return join_prices(v2, holdout)


def synthetic():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", "2026-12-31")
    walk = 100 * (1 + rng.normal(0.0003, 0.012, (len(idx), 38))).cumprod(axis=0)
    return pd.DataFrame(walk, index=idx, columns=[f"S{i}" for i in range(38)])


def interval(r):
    return bootstrap_sharpe_ci(r) if r.std() > 0 else (0.0, 0.0)


def ledger_row(today, name, r, note):
    return f"{today},{name},,,,,{sharpe(r):.3f},{max_drawdown(r):.3f}," + note


def main():
    t_start = time.time()
    if OUT.exists() and not SMOKE:
        raise SystemExit(f"{OUT} exists. The holdout is spent. Do not rerun.")
    prices = synthetic() if SMOKE else load_real()
    dates, cols = prices.index, list(prices.columns)
    data = make_features(prices).join(triple_barrier(prices, vol20(prices)))
    windows = make_windows(prices)
    d = data.index.get_level_values("date")
    train = np.asarray(d <= TRAIN_END) & (data["t1"] < TEST_START).to_numpy()
    test = np.asarray(d >= TEST_START)

    def to_returns(pos):
        pos = pos.reindex(columns=cols).fillna(0.0)
        return portfolio_returns(prices, pos).loc[EVAL_START:], pos.loc[TEST_START:]

    def run(kind, seed=0, shuffle_seed=None):
        pos = holdout_positions(
            data,
            dates,
            train,
            test,
            kind,
            windows=windows,
            seed=seed,
            shuffle_seed=shuffle_seed,
            epochs=EPOCHS,
        )
        return to_returns(pos)

    hold = pd.DataFrame(1.0, index=dates, columns=cols)
    bench = portfolio_returns(prices, hold, buy_cost=0, sell_cost=0).loc[EVAL_START:]
    if len(bench) < 240:
        raise SystemExit(f"Holdout looks incomplete: {len(bench)} evaluation days.")
    sbench = float(sharpe(bench))

    z_pos = prices.apply(lambda c: zscore_positions(c, window=20, entry=-1.0, exit_=0.0))
    z_pos.loc[:TRAIN_END] = 0.0
    z_r, z_p = to_returns(z_pos)
    runs = {"zscore": [(float(sharpe(z_r)), z_r, z_p)]}
    for kind in ("gbm", "conformal"):
        r, p = run(kind)
        runs[kind] = [(float(sharpe(r)), r, p)]
    for kind in ("lstm", "tcn"):
        runs[kind] = []
        for s in SEEDS:
            r, p = run(kind, seed=s)
            runs[kind].append((float(sharpe(r)), r, p))
    shuffled = {}
    for kind, n in SHUFFLES.items():
        sh, ex = [], []
        for k in range(2 if SMOKE else n):
            r, p = run(kind, shuffle_seed=k)
            sh.append(float(sharpe(r)))
            ex.append(exposure(p)[0])
        shuffled[kind] = (sh, ex)

    lines = [f"Evaluation days: {len(bench)}, stocks: {len(cols)}, benchmark Sharpe: {sbench:.3f}"]
    ledger_rows, today = [], date.today().isoformat()
    for kind, rs in runs.items():
        order = np.argsort([x[0] for x in rs])
        s_med, r_med, p_med = rs[order[len(rs) // 2]]
        lo, hi = interval(r_med)
        ok12 = s_med > sbench and lo > 0
        label = kind.upper()
        if kind in shuffled:
            sh, ex = shuffled[kind]
            p95 = float(np.percentile(sh, 95))
            verdict = "PASS" if (ok12 and s_med >= p95) else "NO EDGE"
            lines.append(
                f"{label} shuffled: mean {np.mean(sh):.3f}, 95th pct {p95:.3f}, max {np.max(sh):.3f}"
            )
            lines.append(f"{label} shuffled mean exposure: {np.mean(ex):.1%} of stock-days")
        else:
            verdict = "PASS" if ok12 else "NO EDGE"
        if len(rs) > 1:
            lines.append(f"{label} seed Sharpes: {[round(x[0], 3) for x in rs]}")
        stock_days, days = exposure(p_med)
        lines.append(f"{label} Sharpe {s_med:.3f} (maxDD {max_drawdown(r_med):.1%})")
        lines.append(f"{label} interval [{lo:.3f}, {hi:.3f}]")
        lines.append(f"{label} exposure: {stock_days:.1%} of stock-days, {days:.1%} of days")
        lines.append(f"{label} verdict: {verdict}")
        ledger_rows.append(ledger_row(today, f"{kind}_holdout_v9", r_med, "holdout 2026 one fit"))
    text = "\n".join(lines)
    print(f"Finished in {time.time() - t_start:.0f}s")
    if SMOKE:
        print("Smoke run OK. Nothing written.")
        return
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    old = LEDGER.read_text(encoding="utf-8")
    if not old.endswith("\n"):
        old += "\n"
    LEDGER.write_text(old + "\n".join(ledger_rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
