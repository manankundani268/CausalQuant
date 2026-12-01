import numpy as np
import yfinance as yf

from causalquant.config import load_config
from causalquant.data.loader import download_prices
from causalquant.data.validate import validate_prices

ticker = "RELIANCE.NS"

data = yf.download(ticker, start="2020-01-01", end="2025-12-31", interval="1d")
returns = data["Close"].pct_change()

print(data.head())
print(f"Shape of data: {data.shape}")
print(returns)
returns = returns.dropna()
print(f"Mean of returns: {returns.mean()}")
print(f"Standard deviation of returns: {returns.std()}")

Annualized_return = returns.mean() * 252
print(f"Annualized return: {Annualized_return}")
Annualized_volatility = returns.std() * (np.sqrt(252))
print(f"Annualized volatility: {Annualized_volatility}")
Sharpe = Annualized_return / Annualized_volatility
print(f"Sharpe Ratio: {Sharpe}")

r_series = returns.squeeze()
equity = 1.0
peak = 1.0
worst = 0.0
worst_date = None
drawdowns = []

eq_vec = (1 + r_series).cumprod()
peak_vec = eq_vec.cummax()
dd_vec = eq_vec / peak_vec - 1
print("Vectorized:", dd_vec.min(), dd_vec.idxmin())

for date, r in r_series.items():
    equity = equity * (1 + r)
    peak = max(peak, equity)
    dd = equity / peak - 1
    drawdowns.append(dd)
    if dd < worst:
        worst = dd
        worst_date = date


print("Max drawdown:", worst)
print("Date:", worst_date)
print("Days counted:", len(drawdowns))
print("Difference:", abs(dd_vec.min() - worst))

config = load_config("configs/universe.yaml")

tickers = config["tickers"]
start = config["data"]["start"]
end = config["data"]["end"]

prices = download_prices(tickers, start, end)

validate_prices(prices=prices)

broken = prices.copy()
broken["ICICIBANK.NS"] = float("nan")
try:
    validate_prices(broken)
except ValueError as e:
    print("Caught: ", e)

print(prices.shape)
print(prices.head())

print(prices.isna().sum())
print(prices.index.is_unique)
print(prices.index.is_monotonic_increasing)
print(prices.min())
