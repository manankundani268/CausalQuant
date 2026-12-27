from pathlib import Path

import numpy as np
import pandas as pd

from causalquant.backtest import portfolio_returns, sharpe
from causalquant.config import load_config
from causalquant.data.store import file_hash, load_prices
from causalquant.evaluation import (
    GRID,
    conformal_walk_forward,
    flat_when_stressed,
    grid_returns,
    ml_walk_forward,
    reality_check,
)
from causalquant.features import make_features, triple_barrier, vol20
from causalquant.signals import stressed_flags, zscore_positions

OUT = Path("ledger/reality_check_v10_output.txt")
V5_SHARPE = 1.061


def checked_path(manifest_path):
    manifest = load_config(manifest_path)
    if file_hash(manifest["file"]) != manifest["sha256"]:
        raise SystemExit(f"MISMATCH: {manifest['file']} does not match {manifest_path}.")
    return manifest["file"]


def describe(name, excess, result):
    lines = [f"{name}: {excess.shape[1]} strategies, {len(excess)} days"]
    for col in excess.columns:
        lines.append(f"  {col}: mean excess {excess[col].mean() * 1e4:.2f} bps/day")
    lines.append(f"  best: {result['best']}, statistic {result['statistic']:.3f}")
    lines.append(f"  p-value: {result['p_value']:.3f}")
    verdict = "reject" if result["p_value"] < 0.05 else "cannot reject"
    lines.append(f"  Verdict {name}: {verdict} (p {result['p_value']:.3f})")
    return lines


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. The run is spent. Do not rerun.")

    p5 = load_prices(checked_path("data_manifest.yaml")).loc["2020-01-01":"2022-12-31"]
    grid = grid_returns(p5)
    grid.columns = [f"z{w}_{e}_{x}" for (w, e, x) in GRID]
    hold5 = pd.DataFrame(1.0, index=p5.index, columns=p5.columns)
    bench5 = portfolio_returns(p5, hold5, buy_cost=0, sell_cost=0)
    excess1 = grid.sub(bench5.reindex(grid.index), axis=0).dropna()

    cfg = load_config("configs/universe_v2.yaml")["data"]
    p38 = load_prices(checked_path(cfg["manifest"])).loc["2020-01-01":"2022-12-31"]
    dates, cols = p38.index, list(p38.columns)
    data = make_features(p38).join(triple_barrier(p38, vol20(p38)))
    start = dates[np.linspace(0, len(dates), 7).astype(int)[1]]

    def to_returns(pos):
        return portfolio_returns(p38, pos.reindex(columns=cols).fillna(0.0)).loc[start:]

    pos_a = ml_walk_forward(data, dates).reindex(columns=cols).fillna(0.0)
    a = to_returns(pos_a)
    if abs(sharpe(a) - V5_SHARPE) >= 0.0005:
        raise SystemExit(f"Pipeline check failed: Arm A gives {sharpe(a):.4f}. Nothing is spent.")
    b = to_returns(conformal_walk_forward(data, dates, use_conformal=False)[0])
    c = to_returns(conformal_walk_forward(data, dates)[0])
    d = to_returns(flat_when_stressed(pos_a, stressed_flags(p38)))
    z_pos = p38.apply(lambda col: zscore_positions(col, window=20, entry=-1.0, exit_=0.0))
    z = portfolio_returns(p38, z_pos).loc[start:]
    hold38 = pd.DataFrame(1.0, index=dates, columns=cols)
    bench = portfolio_returns(p38, hold38, buy_cost=0, sell_cost=0).loc[start:]
    series = pd.DataFrame({"A": a, "B": b, "C": c, "D": d, "Z": z})
    excess2 = series.sub(bench, axis=0).dropna()

    lines = ["Pipeline check OK: Arm A reproduces Part 8."]
    lines += describe("RC-1", excess1, reality_check(excess1))
    lines += describe("RC-2", excess2, reality_check(excess2))
    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
