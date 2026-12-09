import pandas as pd

from causalquant.data import loader

dates = pd.date_range("2024-01-01", periods=3)


def test_retry_fills_empty_column(monkeypatch):
    calls = []

    def fake_fetch(tickers, start, end):
        calls.append(list(tickers))
        if len(calls) == 1:
            return pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [None, None, None]}, index=dates)
        return pd.DataFrame({"B": [4.0, 5.0, 6.0]}, index=dates)

    monkeypatch.setattr(loader, "_fetch", fake_fetch)
    prices = loader.download_prices(["A", "B"], "2024-01-01", "2024-01-05", wait=0)
    assert not prices.isna().all().any()
    assert calls[1] == ["B"]  # only the empty one was re-fetched


def test_gives_up_and_leaves_column_empty(monkeypatch):
    calls = []

    def fake_fetch(tickers, start, end):
        calls.append(1)
        return pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [None, None, None]}, index=dates)

    monkeypatch.setattr(loader, "_fetch", fake_fetch)
    prices = loader.download_prices(["A", "B"], "2024-01-01", "2024-01-05", retries=3, wait=0)
    assert prices["B"].isna().all()  # validate_prices will catch this
    assert len(calls) == 4
