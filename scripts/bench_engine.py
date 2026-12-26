import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from causalquant.backtest import net_returns, portfolio_returns, sharpe
from causalquant.backtest_batch import (
    batch_net_returns,
    batch_sharpe,
    null_percentile_batch,
    torch_net_returns,
    torch_portfolio_returns,
    torch_sharpe,
)

LABEL = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "laptop-cpu"
OUT = Path(f"ledger/bench_{LABEL}.txt")
DAYS, STOCKS = 747, 38
STRATEGY_SIZES = [1, 10, 100, 1000, 10000]
NULL_SIZES = [200, 1000, 5000]
PANDAS_MAX = 1000
CHUNK = 250
REPEATS = 5


def synthetic():
    rng = np.random.default_rng(0)
    p = 100 * (1 + rng.normal(0, 0.01, (DAYS, STOCKS))).cumprod(axis=0)
    idx = pd.date_range("2020-01-01", periods=DAYS, freq="B")
    return pd.DataFrame(p, index=idx, columns=[f"S{i}" for i in range(STOCKS)])


def timed(fn, *args, sync=None):
    fn(*args)  # warm-up
    times = []
    for _ in range(REPEATS):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn(*args)
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def pandas_engine(one, series):
    return [sharpe(net_returns(one, x)) for x in series]


def numpy_engine(one, pos):
    return batch_sharpe(batch_net_returns(one, pos))


def torch_engine(t_prices, t_pos):
    return torch_sharpe(torch_net_returns(t_prices, t_pos))


def torch_engine_transfer(one, pos, dev, dt):
    import torch

    t_prices = torch.as_tensor(one, device=dev, dtype=dt)
    t_pos = torch.as_tensor(pos, device=dev, dtype=dt)
    return torch_sharpe(torch_net_returns(t_prices, t_pos)).cpu()


def pandas_null(prices, n):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        rand = pd.DataFrame(
            rng.choice([-1.0, 1.0], size=prices.shape), index=prices.index, columns=prices.columns
        )
        out.append(sharpe(portfolio_returns(prices, rand, buy_cost=0, sell_cost=0)))
    return out


def numpy_null(prices_np, n):
    return null_percentile_batch(prices_np, 0.0, n=n, seed=0, chunk=CHUNK)


def torch_null(prices_np, n, dev, dt):
    import torch

    p = torch.as_tensor(prices_np, device=dev, dtype=dt)
    gen = torch.Generator(device=dev).manual_seed(0)
    out = []
    for start in range(0, n, CHUNK):
        k = min(CHUNK, n - start)
        pos = torch.randint(0, 2, (k, DAYS, STOCKS), device=dev, generator=gen).to(dt) * 2 - 1
        out.append(torch_sharpe(torch_portfolio_returns(p, pos, 0.0, 0.0)))
    return torch.cat(out)


def torch_setups():
    try:
        import torch
    except ImportError:
        return []
    setups = [("torch-cpu-f64", torch.device("cpu"), torch.float64)]
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        setups.append(("torch-gpu-f64", dev, torch.float64))
        setups.append(("torch-gpu-f32", dev, torch.float32))
    return setups


def sync_for(dev):
    import torch

    return torch.cuda.synchronize if dev.type == "cuda" else None


def agreement_gate(prices, setups):
    import torch

    one = prices["S0"]
    pos = np.random.default_rng(1).choice([-1.0, 0.0, 1.0], size=(20, DAYS))
    got = batch_net_returns(one.to_numpy(), pos)
    for i in range(20):
        want = net_returns(one, pd.Series(pos[i], index=one.index)).to_numpy()
        if np.abs(got[i] - want).max() > 1e-12:
            raise SystemExit("GATE FAILED: numpy-batch differs from pandas. No timing reported.")
    want_sharpe = batch_sharpe(got)
    for name, dev, dt in setups:
        t_ret = torch_net_returns(
            torch.as_tensor(one.to_numpy(), device=dev, dtype=dt),
            torch.as_tensor(pos, device=dev, dtype=dt),
        )
        diff = np.abs(torch_sharpe(t_ret).cpu().numpy() - want_sharpe).max()
        if diff > (1e-9 if dt == torch.float64 else 1e-3):
            raise SystemExit(f"GATE FAILED: {name} Sharpe differs by {diff}. No timing reported.")
    return "Agreement gate passed (numpy, torch)."


def fmt(name, size, seconds):
    return f"  {name:14s} n={size:>6d}  {seconds * 1000:11.2f} ms"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. Delete it by hand to re-measure on purpose.")
    prices = synthetic()
    one, one_s = prices["S0"].to_numpy(), prices["S0"]
    setups = torch_setups()
    lines = [agreement_gate(prices, setups)]
    lines.append(f"Label: {LABEL}. Python {sys.version.split()[0]}, {platform.platform()}")
    lines.append(f"Processor: {platform.processor()}")
    lines.append(f"numpy {np.__version__}, pandas {pd.__version__}")
    if setups:
        import torch

        lines.append(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"GPU: {torch.cuda.get_device_name(0)}")
    lines.append("A. single-asset engine plus Sharpe, median of 5 repeats")
    for s in STRATEGY_SIZES:
        pos = np.random.default_rng(2).choice([-1.0, 0.0, 1.0], size=(s, DAYS))
        if s <= PANDAS_MAX:
            series = [pd.Series(p, index=prices.index) for p in pos]
            lines.append(fmt("pandas-loop", s, timed(pandas_engine, one_s, series)))
        lines.append(fmt("numpy-batch", s, timed(numpy_engine, one, pos)))
        for name, dev, dt in setups:
            import torch

            t_prices = torch.as_tensor(one, device=dev, dtype=dt)
            t_pos = torch.as_tensor(pos, device=dev, dtype=dt)
            sync = sync_for(dev)
            lines.append(fmt(name, s, timed(torch_engine, t_prices, t_pos, sync=sync)))
            if dev.type == "cuda":
                took = timed(torch_engine_transfer, one, pos, dev, dt, sync=sync)
                lines.append(fmt(name + "+xfer", s, took))
    lines.append("B. null model: n random +1/-1 books on 38 stocks, zero costs")
    prices_np = prices.to_numpy()
    for n in NULL_SIZES:
        if n <= PANDAS_MAX:
            lines.append(fmt("pandas-loop", n, timed(pandas_null, prices, n)))
        lines.append(fmt("numpy-batch", n, timed(numpy_null, prices_np, n)))
        for name, dev, dt in setups:
            lines.append(fmt(name, n, timed(torch_null, prices_np, n, dev, dt, sync=sync_for(dev))))

    real = Path("data/raw/prices.parquet")
    if real.exists():
        from causalquant.data.store import load_prices
        from causalquant.signals import zscore_positions

        real_prices = load_prices(real)
        pos = real_prices.apply(lambda c: zscore_positions(c, window=20))
        gross = sharpe(portfolio_returns(real_prices, pos, buy_cost=0, sell_cost=0))
        pct, _ = null_percentile_batch(real_prices.to_numpy(), gross, n=200, seed=0)
        lines.append(f"Reproduction on real 5-stock data: batched percentile {pct:.1f}")
        lines.append("  (tearsheet printed 82.5; a small gap means the random streams differ)")

    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
