from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from causalquant.backtest import max_drawdown, portfolio_returns, sharpe
from causalquant.config import load_config
from causalquant.data.store import file_hash, load_prices
from causalquant.evaluation import bootstrap_sharpe_ci, ml_walk_forward
from causalquant.features import make_features, triple_barrier, vol20
from causalquant.signals import zscore_positions

CONFIG = "configs/universe_v2.yaml"
LEDGER = Path("ledger/trials.csv")
OUT = Path("ledger/ml_v5_output.txt")


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. The real run is spent. Do not rerun.")
    cfg = load_config(CONFIG)
    data_path = cfg["data"]["file"]
    if file_hash(data_path) != load_config(cfg["data"]["manifest"])["sha256"]:
        raise SystemExit("MISMATCH: data file does not match the manifest.")

    prices = load_prices(data_path).loc["2020-01-01":"2022-12-31"]
    dates, cols = prices.index, list(prices.columns)
    data = make_features(prices).join(triple_barrier(prices, vol20(prices)))
    start = dates[np.linspace(0, len(dates), 7).astype(int)[1]]

    def run(**kw):
        pos = ml_walk_forward(data, dates, **kw).reindex(columns=cols).fillna(0.0)
        return portfolio_returns(prices, pos).loc[start:]

    z_pos = prices.apply(lambda c: zscore_positions(c, window=20, entry=-1.0, exit_=0.0))
    cand = (z_pos == 1.0).stack()
    cand.index.names = ["date", "ticker"]

    a = run()
    b = run(candidates=cand)
    z = portfolio_returns(prices, z_pos).loc[start:]
    hold = pd.DataFrame(1.0, index=dates, columns=cols)
    bench = portfolio_returns(prices, hold, buy_cost=0, sell_cost=0).loc[start:]
    shuffled = [sharpe(run(shuffle_seed=s)) for s in range(50)]

    sa, sb, sbench = sharpe(a), sharpe(b), sharpe(bench)
    lo, hi = bootstrap_sharpe_ci(a)
    p95 = float(np.percentile(shuffled, 95))
    verdict = "PASS" if (sa > sbench and lo > 0 and sa >= p95) else "NO EDGE"

    lines = [
        f"Dev days: {len(dates)}, stitched test days: {len(a)}, stocks: {len(cols)}",
        f"Arm A Sharpe after costs:       {sa:.3f}  (maxDD {max_drawdown(a):.1%})",
        f"Benchmark Sharpe (same days):   {sbench:.3f}",
        f"95% bootstrap interval (Arm A): [{lo:.3f}, {hi:.3f}]",
        f"Shuffled-label Sharpes: mean {np.mean(shuffled):.3f} ",
        f"95th pct {p95:.3f}, max {np.max(shuffled):.3f}",
        f"Arm B (descriptive) Sharpe:     {sb:.3f}  (maxDD {max_drawdown(b):.1%})",
        f"Z-score rule (descriptive):     {sharpe(z):.3f}",
        f"Verdict: {verdict}",
    ]
    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    today = date.today().isoformat()
    rows = [
        (
            f"{today},gbm_arm_a_v5,,,,,{sa:.3f},{max_drawdown(a):.3f},"
            "dev 2020-2022 38 stocks fixed boosting model"
        ),
        (
            f"{today},gbm_meta_arm_b_v5,,,,,{sb:.3f},{max_drawdown(b):.3f},"
            "descriptive only meta-label on zscore candidates"
        ),
    ]
    old = LEDGER.read_text(encoding="utf-8")
    if not old.endswith("\n"):
        old += "\n"
    LEDGER.write_text(old + "\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
