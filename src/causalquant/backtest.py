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
