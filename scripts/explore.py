import yfinance as yf
import pandas as pd
import numpy as np

ticker = 'RELIANCE.NS'

data = yf.download(ticker,start='2020-01-01',end = '2025-12-31',interval = '1d')
returns = data['Close'].pct_change()

print(data.head())
print(f'Shape of data: {data.shape}')
print(returns)
returns = returns.dropna()
print(f'Mean of returns: {returns.mean()}')
print(f'Standard deviation of returns: {returns.std()}')

Annualized_return = returns.mean()*252
print(f'Annualized return: {Annualized_return}')
Annualized_volatility = returns.std()*(np.sqrt(252))
print(f'Annualized volatility: {Annualized_volatility}')
Sharpe = Annualized_return/Annualized_volatility
print(f'Sharpe Ratio: {Sharpe}')