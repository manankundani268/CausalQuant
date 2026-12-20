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
    exposure,
    ml_walk_forward,
    seq_walk_forward,
)
from causalquant.features import make_features, make_windows, triple_barrier, vol20

CONFIG = "configs/universe_v2.yaml"
LEDGER = Path("ledger/trials.csv")
OUT = Path("ledger/seq_v6_output.txt")
V5_SHARPE = 1.061
SMOKE = "--smoke" in sys.argv
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
N_SHUFFLED = 2 if SMOKE else 20
EPOCHS = 1 if SMOKE else 20


def main():
    if OUT.exists() and not SMOKE:
        raise SystemExit(f"{OUT} exists. The real run is spent. Do not rerun.")
    cfg = load_config(CONFIG)
    data_path = cfg["data"]["file"]
    if file_hash(data_path) != load_config(cfg["data"]["manifest"])["sha256"]:
        raise SystemExit("MISMATCH: data file does not match the manifest.")

    prices = load_prices(data_path).loc["2020-01-01":"2022-12-31"]
    dates, cols = prices.index, list(prices.columns)
    data = make_features(prices).join(triple_barrier(prices, vol20(prices)))
    windows = make_windows(prices)
    start = dates[np.linspace(0, len(dates), 7).astype(int)[1]]

    def to_returns(pos):
        pos = pos.reindex(columns=cols).fillna(0.0)
        return portfolio_returns(prices, pos).loc[start:], pos.loc[start:]

    hold = pd.DataFrame(1.0, index=dates, columns=cols)
    bench = portfolio_returns(prices, hold, buy_cost=0, sell_cost=0).loc[start:]

    boost_r, boost_pos = to_returns(ml_walk_forward(data, dates))
    if abs(sharpe(boost_r) - V5_SHARPE) >= 0.0005:
        raise SystemExit(
            f"Pipeline check failed: boosting gives {sharpe(boost_r):.4f}, "
            f"expected {V5_SHARPE}. Nothing is spent."
        )
    print("Pipeline check OK: boosting reproduces the Part 8 Sharpe.")

    results = {}
    for kind in ("lstm", "tcn"):
        t0 = time.time()
        runs = []
        for s in SEEDS:
            pos = seq_walk_forward(data, windows, dates, kind, seed=s, epochs=EPOCHS)
            r, p = to_returns(pos)
            runs.append((sharpe(r), r, p))
        shuffled = []
        for k in range(N_SHUFFLED):
            pos = seq_walk_forward(
                data, windows, dates, kind, seed=0, shuffle_seed=k, epochs=EPOCHS
            )
            shuffled.append(sharpe(to_returns(pos)[0]))
        results[kind] = (runs, shuffled)
        print(f"{kind} finished in {time.time() - t0:.0f}s")

    if SMOKE:
        print("Smoke run OK. Nothing written. Real run is about 170x the time above.")
        return

    sbench = sharpe(bench)
    lines = [
        f"Dev days: {len(dates)}, stitched test days: {len(bench)}, stocks: {len(cols)}",
        f"Benchmark Sharpe (same days): {sbench:.3f}",
        (
            f"Boosting re-run: Sharpe {sharpe(boost_r):.3f}, exposure "
            f"{exposure(boost_pos)[0]:.1%} of stock-days, "
            f"{exposure(boost_pos)[1]:.1%} of days"
        ),
    ]
    ledger_rows, today = [], date.today().isoformat()
    for kind, (runs, shuffled) in results.items():
        order = np.argsort([r[0] for r in runs])
        s_med, r_med, p_med = runs[order[len(runs) // 2]]
        lo, hi = bootstrap_sharpe_ci(r_med)
        p95 = float(np.percentile(shuffled, 95))
        verdict = "PASS" if (s_med > sbench and lo > 0 and s_med >= p95) else "NO EDGE"
        ex = exposure(p_med)
        lines += [
            f"{kind.upper()} seed Sharpes: {[round(r[0], 3) for r in runs]}",
            f"{kind.upper()} median-seed Sharpe: {s_med:.3f} (maxDD {max_drawdown(r_med):.1%})",
            f"{kind.upper()} 95% bootstrap interval: [{lo:.3f}, {hi:.3f}]",
            (
                f"{kind.upper()} shuffled: mean {np.mean(shuffled):.3f}, "
                f"95th pct {p95:.3f}, max {np.max(shuffled):.3f}"
            ),
            f"{kind.upper()} exposure: {ex[0]:.1%} of stock-days, {ex[1]:.1%} of days",
            f"{kind.upper()} verdict: {verdict}",
        ]
        ledger_rows.append(
            f"{today},{kind}_v6,,,,,{s_med:.3f},{max_drawdown(r_med):.3f},"
            "dev 2020-2022 38 stocks 5 seeds median"
        )
    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    old = LEDGER.read_text(encoding="utf-8")
    if not old.endswith("\n"):
        old += "\n"
    LEDGER.write_text(old + "\n".join(ledger_rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
