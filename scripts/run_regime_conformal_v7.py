import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from causalquant.backtest import max_drawdown, portfolio_returns, sharpe
from causalquant.config import load_config
from causalquant.data.store import file_hash, load_prices
from causalquant.evaluation import (
    bootstrap_sharpe_ci,
    conformal_walk_forward,
    exposure,
    flat_when_stressed,
    ml_walk_forward,
    regime_sharpes,
)
from causalquant.features import make_features, triple_barrier, vol20
from causalquant.signals import stressed_flags, zscore_positions

CONFIG = "configs/universe_v2.yaml"
LEDGER = Path("ledger/trials.csv")
OUT = Path("ledger/regime_conformal_v7_output.txt")
V5_SHARPE = 1.061
SMOKE = "--smoke" in sys.argv
N_SHUFFLED = 2 if SMOKE else 50


def ex_text(pos):
    stock_days, days = exposure(pos)
    return f"{stock_days:.1%} of stock-days, {days:.1%} of days"


def stitched_coverage(cov, col, count):
    weight = cov[count]
    return float(np.nansum(cov[col] * weight) / max(weight.sum(), 1))


def ledger_row(today, name, r, note):
    return f"{today},{name},,,,,{sharpe(r):.3f},{max_drawdown(r):.3f},{note}"


def main():
    t_start = time.time()
    if OUT.exists() and not SMOKE:
        raise SystemExit(f"{OUT} exists. The real run is spent. Do not rerun.")
    cfg = load_config(CONFIG)
    data_path = cfg["data"]["file"]
    if file_hash(data_path) != load_config(cfg["data"]["manifest"])["sha256"]:
        raise SystemExit("MISMATCH: data file does not match the manifest.")

    prices = load_prices(data_path).loc["2020-01-01":"2022-12-31"]
    dates, cols = prices.index, list(prices.columns)
    data = make_features(prices).join(triple_barrier(prices, vol20(prices)))
    start = dates[np.linspace(0, len(dates), 7).astype(int)[1]]
    stressed = stressed_flags(prices)

    def to_returns(pos):
        pos = pos.reindex(columns=cols).fillna(0.0)
        return portfolio_returns(prices, pos).loc[start:], pos.loc[start:]

    pos_a = ml_walk_forward(data, dates).reindex(columns=cols).fillna(0.0)
    a, a_pos = to_returns(pos_a)
    if abs(sharpe(a) - V5_SHARPE) >= 0.0005:
        raise SystemExit(
            f"Pipeline check failed: Arm A gives {sharpe(a):.4f}, "
            f"expected {V5_SHARPE}. Nothing is spent."
        )
    print("Pipeline check OK: Arm A reproduces the Part 8 Sharpe.")

    pos_b, _ = conformal_walk_forward(data, dates, use_conformal=False)
    b, b_pos = to_returns(pos_b)
    pos_c, cov = conformal_walk_forward(data, dates)
    c, c_pos = to_returns(pos_c)
    d, d_pos = to_returns(flat_when_stressed(pos_a, stressed))

    shuffled, shuffled_exposure = [], []
    for k in range(N_SHUFFLED):
        pos_s, _ = conformal_walk_forward(data, dates, shuffle_seed=k)
        r_s, p_s = to_returns(pos_s)
        shuffled.append(float(sharpe(r_s)))
        shuffled_exposure.append(exposure(p_s)[0])
    print(f"Arms and shuffled runs finished in {time.time() - t_start:.0f}s")

    if SMOKE:
        print("Smoke run OK. Nothing written. Real run is up to about 10x the time above.")
        return

    z_pos = prices.apply(lambda col: zscore_positions(col, window=20, entry=-1.0, exit_=0.0))
    z = portfolio_returns(prices, z_pos).loc[start:]
    hold = pd.DataFrame(1.0, index=dates, columns=cols)
    bench = portfolio_returns(prices, hold, buy_cost=0, sell_cost=0).loc[start:]
    sbench = float(sharpe(bench))

    lo, hi = bootstrap_sharpe_ci(c) if c.std() > 0 else (0.0, 0.0)
    p95 = float(np.percentile(shuffled, 95))
    sc = float(sharpe(c))
    verdict = "PASS" if (sc > sbench and lo > 0 and sc >= p95) else "NO EDGE"
    cov0 = stitched_coverage(cov, "cov0", "n0")
    cov1 = stitched_coverage(cov, "cov1", "n1")
    holds = abs(cov0 - 0.9) <= 0.05 and abs(cov1 - 0.9) <= 0.05

    lines = []
    lines.append(f"Dev days: {len(dates)}, stitched test days: {len(bench)}, stocks: {len(cols)}")
    lines.append(f"Benchmark Sharpe (same days): {sbench:.3f}")
    lines.append(f"Stressed share of stitched days: {stressed.loc[start:].mean():.1%}")
    for name, r, pos in (("Arm A", a, a_pos), ("Arm B", b, b_pos), ("Arm C", c, c_pos)):
        lines.append(f"{name} Sharpe {sharpe(r):.3f} (maxDD {max_drawdown(r):.1%})")
        lines.append(f"{name} exposure: {ex_text(pos)}")
    lines.append(f"Arm D Sharpe {sharpe(d):.3f} (maxDD {max_drawdown(d):.1%})")
    lines.append(f"Arm D exposure: {ex_text(d_pos)}")
    lines.append(f"Arm C 95% bootstrap interval: [{lo:.3f}, {hi:.3f}]")
    lines.append(f"Shuffled Arm C: mean {np.mean(shuffled):.3f}, 95th pct {p95:.3f}")
    lines.append(f"Shuffled Arm C max {np.max(shuffled):.3f}")
    lines.append(f"Shuffled Arm C mean exposure: {np.mean(shuffled_exposure):.1%} of stock-days")
    for _, row in cov.iterrows():
        text = f"  fold {int(row.fold)}: n_cal {int(row.n_cal)}"
        text += f", cov0 {row.cov0:.3f}, cov1 {row.cov1:.3f}, held {row.share_held:.1%}"
        lines.append(text)
    lines.append(f"Stitched coverage: class 0 {cov0:.3f}, class 1 {cov1:.3f}")
    lines.append(f"Coverage holds (both within 0.05 of 0.90): {holds}")
    for name, r in (("Arm A", a), ("Arm C", c), ("Z-score", z)):
        calm, stress, n_calm, n_stress = regime_sharpes(r, stressed)
        text = f"{name} calm Sharpe {calm:.3f} ({n_calm} days)"
        lines.append(text + f", stressed {stress:.3f} ({n_stress} days)")
    lines.append(f"Arm C verdict: {verdict}")

    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    today = date.today().isoformat()
    rows = [
        ledger_row(today, "gbm_fit75_arm_b_v7", b, "descriptive fit on 75pct of training rows"),
        ledger_row(today, "conformal_arm_c_v7", c, "dev 2020-2022 38 stocks conformal alpha 0.10"),
        ledger_row(today, "gbm_calm_only_arm_d_v7", d, "descriptive flat on stressed days"),
    ]
    old = LEDGER.read_text(encoding="utf-8")
    if not old.endswith("\n"):
        old += "\n"
    LEDGER.write_text(old + "\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
