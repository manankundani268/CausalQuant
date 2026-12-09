import sys

from causalquant.config import all_tickers, load_config
from causalquant.data.loader import download_prices

config = load_config(sys.argv[1])
asked = all_tickers(config)
prices = download_prices(asked, config["data"]["start"], config["data"]["end"])

print("rows:", len(prices))
print("asked but not returned:", sorted(set(asked) - set(prices.columns)))
missing = prices.isna().mean().sort_values(ascending=False)
print("tickers with missing days:")
print(missing[missing > 0])
low = prices.min()
print("zero or negative prices:", list(low[low <= 0].index))
