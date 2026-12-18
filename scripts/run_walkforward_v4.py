from datetime import date
from pathlib import Path

import pandas as pd

from causalquant.backtest import max_drawdown, portfolio_returns, risk_overlay, sharpe
from causalquant.config import load_config
from causalquant.data.store import file_hash, load_prices
from causalquant.evaluation import (
    GRID,
    bootstrap_sharpe_ci,
    grid_returns,
    pbo,
    purged_kfold_picks,
    walk_forward_fit,
)

DATA = "data/raw/prices.parquet"
LEDGER = Path("ledger/trials.csv")
OUT = Path("ledger/walkforward_v4_output.txt")


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. The real run is spent. Do not rerun.")
    if file_hash(DATA) != load_config("data_manifest.yaml")["sha256"]:
        raise SystemExit("MISMATCH: data file does not match the manifest.")

    prices = load_prices(DATA).loc["2020-01-01":"2022-12-31"]
    rets = grid_returns(prices)
    stitched, picks = walk_forward_fit(rets)
    purged = purged_kfold_picks(rets)
    p = pbo(rets)

    hold = pd.DataFrame(1.0, index=prices.index, columns=prices.columns)
    bench = portfolio_returns(prices, hold, buy_cost=0, sell_cost=0).loc[stitched.index]
    s, b = sharpe(stitched), sharpe(bench)
    lo, hi = bootstrap_sharpe_ci(stitched)
    verdict = "PASS" if (s > b and lo > 0 and p < 0.5) else "NO EDGE"
    over = risk_overlay(stitched)

    lines = [
        f"Dev days: {len(rets)}, stitched test days: {len(stitched)}",
        f"Walk-forward picks (window, entry, exit): {[GRID[i] for i in picks]}",
        f"Walk-forward Sharpe after costs: {s:.3f}",
        f"Benchmark Sharpe (same days):   {b:.3f}",
        f"95% bootstrap interval:         [{lo:.3f}, {hi:.3f}]",
        f"PBO:                            {p:.3f}",
        f"Max drawdown (stitched):        {max_drawdown(stitched):.1%}",
        "Purged k-fold (pick, test Sharpe):",
        *[f"  block {j}: {GRID[int(r.pick)]}  {r.test_sharpe:.3f}" for j, r in purged.iterrows()],
        f"Overlay (descriptive only): Sharpe {sharpe(over):.3f}, maxDD {max_drawdown(over):.1%}",
        f"Verdict: {verdict}",
    ]
    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)

    today = date.today().isoformat()
    rows = [
        f"{today},zscore_grid_v4,{w},{e},{x},,{sharpe(rets[i]):.3f},"
        f"{max_drawdown(rets[i]):.3f},dev 2020-2022 full-period net 5-stock EW"
        for i, (w, e, x) in enumerate(GRID)
    ]
    rows.append(
        f"{today},wf_risk_overlay_v4,,,,,{sharpe(over):.3f},{max_drawdown(over):.3f},"
        "descriptive only target vol 10pct stop 15pct cooldown 20"
    )
    old = LEDGER.read_text(encoding="utf-8")
    if not old.endswith("\n"):
        old += "\n"
    LEDGER.write_text(old + "\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
