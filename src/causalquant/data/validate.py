import pandas as pd


def validate_prices(prices: pd.DataFrame, max_missing: float = 0.02) -> None:
    """Raise ValueError if the price table is unusable."""
    empty = prices.columns[prices.isna().all()].tolist()
    if empty:
        raise ValueError(f"No data for tickers: {empty}")

    missing = prices.isna().mean()
    too_many = missing[missing > max_missing]
    if not too_many.empty:
        raise ValueError(f"Too much missing data (limit {max_missing:.0%}): {too_many.to_dict()}")

    if not prices.index.is_unique:
        raise ValueError("Duplicate dates in index")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dates are not sorted oldest to newest")

    bad = prices.columns[(prices <= 0).any()].tolist()
    if bad:
        raise ValueError(f"Zero or negative prices for tickers: {bad}")
