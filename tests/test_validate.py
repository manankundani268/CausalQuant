import pandas as pd
import pytest

from causalquant.data.validate import validate_prices


@pytest.fixture
def good_prices() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "AAA.NS": [10.0, 11.0, 12.0, 11.5, 13.0],
            "BBB.NS": [20.0, 21.0, 19.0, 22.0, 23.0],
        },
        index=dates,
    )


def test_good_data_passes(good_prices):
    validate_prices(good_prices)


def test_empty_column_is_rejected(good_prices):
    good_prices["AAA.NS"] = float("nan")
    with pytest.raises(ValueError, match="No data for tickers"):
        validate_prices(good_prices)


def test_duplicate_dates_are_rejected(good_prices):
    duplicated = pd.concat([good_prices, good_prices]).sort_index()
    with pytest.raises(ValueError, match="Duplicate dates"):
        validate_prices(duplicated)


def test_unsorted_dates_are_rejected(good_prices):
    reversed_prices = good_prices.iloc[::-1]  # newest first, no duplicates
    with pytest.raises(ValueError, match="not sorted"):
        validate_prices(reversed_prices)


def test_zero_price_is_rejected(good_prices):
    good_prices.iloc[2, 0] = 0.0
    with pytest.raises(ValueError, match="Zero or negative prices"):
        validate_prices(good_prices)


def test_negative_price_is_rejected(good_prices):
    good_prices.iloc[3, 1] = -5.0
    with pytest.raises(ValueError, match="Zero or negative prices"):
        validate_prices(good_prices)


def test_too_much_missing_data_is_rejected(good_prices):
    good_prices.iloc[1, 0] = float("nan")  # 1 of 5 rows = 20% missing
    with pytest.raises(ValueError, match="Too much missing data"):
        validate_prices(good_prices)


def test_missing_data_within_limit_passes(good_prices):
    good_prices.iloc[1, 0] = float("nan")  # 20% missing, limit raised to 25%
    validate_prices(good_prices, max_missing=0.25)  # must not raise
