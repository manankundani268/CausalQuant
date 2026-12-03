import pandas as pd


def strategy_returns(prices: pd.Series, positions: pd.Series) -> pd.Series:
    """Daily strategy returns for one asset.

    positions[t] is decided at the close of day t, so it earns the return of day t+1.
    """
    if not prices.index.equals(positions.index):
        raise ValueError("prices and positions must have same index")

    asset_returns = prices.pct_change()
    return (positions.shift(1) * asset_returns).dropna()


def net_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """Strategy returns after costs. Costs are fractions: 0.0012"""
    gross = strategy_returns(prices, positions)

    held = positions.shift(1).fillna(0)  # the position actually held each day
    change = held.diff().fillna(0)
    buys = change.clip(lower=0)
    sells = (-change).clip(lower=0)
    cost = buys * buy_cost + sells * sell_cost

    return gross - cost.loc[gross.index]


def sharpe(returns):
    std = returns.std()
    if std == 0:
        return 0.0  # never invested: no risk, no return
    return returns.mean() / std * 252**0.5


def max_drawdown(returns):
    equity = (1 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)  # starting money (1.0) counts as the first peak
    return (equity / peak - 1).min()


def longest_drawdown_days(returns):
    equity = (1 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    under = (equity / peak - 1) < 0  # True on days below a previous peak
    groups = (~under).cumsum()  # a day at a peak starts a new group
    return int(under.groupby(groups).sum().max())


def win_rate(returns):
    traded = returns[returns != 0]  # ignore days spent in cash
    if len(traded) == 0:
        return 0.0
    return (traded > 0).mean()


def profit_factor(returns):
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf")  # no losing days at all
    return gains / losses


def turnover(positions):
    change = positions.diff().fillna(positions.iloc[0])  # the first change starts from 0
    return change.abs().mean()


def portfolio_returns(prices, positions, buy_cost=0.0012, sell_cost=0.0010):
    """Equal weight portfolio: each stoch gets 1/N of the capital"""
    if list(prices.columns) != list(positions.columns):
        raise ValueError("prices and positions must have the same columns")
    return net_returns(prices, positions, buy_cost, sell_cost).mean(axis=1)
