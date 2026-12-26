import numpy as np

TRADING_DAYS = 252


def _net(prices, positions, buy_cost, sell_cost):
    """Time is the last axis. prices (..., T), positions (..., T) broadcast together."""
    prices = np.asarray(prices, dtype=float)
    pos = np.asarray(positions, dtype=float)
    asset = prices[..., 1:] / prices[..., :-1] - 1.0
    held = np.zeros_like(pos)
    held[..., 1:] = pos[..., :-1]  # a decision at the close of day t is held on day t+1
    change = np.zeros_like(pos)
    change[..., 1:] = held[..., 1:] - held[..., :-1]
    cost = np.clip(change, 0, None) * buy_cost + np.clip(-change, 0, None) * sell_cost
    return held[..., 1:] * asset - cost[..., 1:]


def batch_net_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """prices (T,), positions (S, T) -> net returns (S, T-1). Same rules as net_returns."""
    return _net(prices, positions, buy_cost, sell_cost)


def batch_portfolio_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """prices (T, N), positions (n, T, N) -> equal-weight portfolio returns (n, T-1)."""
    pos = np.moveaxis(np.asarray(positions, dtype=float), 1, -1)  # (n, N, T)
    return _net(np.asarray(prices, dtype=float).T, pos, buy_cost, sell_cost).mean(axis=1)


def batch_sharpe(returns):
    """Annualised Sharpe along the last axis. Zero if a row never varies, like sharpe()."""
    returns = np.asarray(returns, dtype=float)
    std = returns.std(axis=-1, ddof=1)
    mean = returns.mean(axis=-1)
    out = np.zeros_like(mean)
    ok = std > 0
    out[ok] = mean[ok] / std[ok] * TRADING_DAYS**0.5
    return out


def null_percentile_batch(prices, real_sharpe, n=200, seed=0, chunk=250):
    """Share (in percent) of n random +1/-1 zero-cost books that real_sharpe beats."""
    prices = np.asarray(prices, dtype=float)
    rng = np.random.default_rng(seed)
    days, stocks = prices.shape
    parts = []
    for start in range(0, n, chunk):
        k = min(chunk, n - start)
        pos = rng.choice([-1.0, 1.0], size=(k, days, stocks))
        parts.append(batch_sharpe(batch_portfolio_returns(prices, pos, 0.0, 0.0)))
    null = np.concatenate(parts)
    return float((null < real_sharpe).mean() * 100), null


def _torch_net(prices, positions, buy_cost, sell_cost):
    import torch

    asset = prices[..., 1:] / prices[..., :-1] - 1.0
    held = torch.zeros_like(positions)
    held[..., 1:] = positions[..., :-1]
    change = torch.zeros_like(positions)
    change[..., 1:] = held[..., 1:] - held[..., :-1]
    cost = change.clamp(min=0) * buy_cost + (-change).clamp(min=0) * sell_cost
    return held[..., 1:] * asset - cost[..., 1:]


def torch_net_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """Same as batch_net_returns, on torch tensors (CPU or GPU)."""
    return _torch_net(prices, positions, buy_cost, sell_cost)


def torch_portfolio_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """prices (T, N), positions (n, T, N) -> (n, T-1)."""
    return _torch_net(prices.T, positions.permute(0, 2, 1), buy_cost, sell_cost).mean(dim=1)


def torch_sharpe(returns):
    import torch

    std = returns.std(dim=-1)
    mean = returns.mean(dim=-1)
    safe = torch.where(std > 0, std, torch.ones_like(std))
    return torch.where(std > 0, mean / safe * TRADING_DAYS**0.5, torch.zeros_like(mean))
