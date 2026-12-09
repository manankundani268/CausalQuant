import time

import yfinance as yf


def _fetch(tickers, start, end):
    return yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]


def download_prices(tickers, start, end, retries=3, wait=2.0):
    prices = _fetch(tickers, start, end)
    for _ in range(retries):
        empty = prices.columns[prices.isna().all()].tolist()
        if not empty:
            break
        time.sleep(wait)
        retry = _fetch(empty, start, end)
        for col in empty:
            if col in retry.columns:
                prices[col] = retry[col]
    return prices
