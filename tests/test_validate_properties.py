import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from causalquant.data.validate import validate_prices

N_ROWS, N_COLS = 10, 3
DATES = pd.date_range("2024-01-01", periods=N_ROWS, freq="D")
COLUMNS = ["A.NS", "B.NS", "C.NS"]

positive_values = arrays(
    np.float64,
    (N_ROWS, N_COLS),
    elements=st.floats(
        min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False
    ),
)


@given(values=positive_values)
def test_complete_positive_tables_always_pass(values):
    prices = pd.DataFrame(values, index=DATES, columns=COLUMNS)
    validate_prices(prices)  # must never raise


@given(
    values=positive_values,
    row=st.integers(0, N_ROWS - 1),
    col=st.integers(0, N_COLS - 1),
    bad=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
)
def test_any_nonpositive_price_is_rejected(values, row, col, bad):
    prices = pd.DataFrame(values, index=DATES, columns=COLUMNS)
    prices.iloc[row, col] = bad
    with pytest.raises(ValueError):
        validate_prices(prices)