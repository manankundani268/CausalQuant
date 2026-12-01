from causalquant.config import load_config
from causalquant.data.loader import download_prices
from causalquant.data.validate import validate_prices
from causalquant.data.store import save_prices, file_hash

config = load_config("configs/universe.yaml")

tickers = config["tickers"]
start = config["data"]["start"]
end = config["data"]["end"]

prices = download_prices(tickers, start, end)

validate_prices(prices=prices)

path = "data/raw/prices.parquet"

save_prices(prices, path)
print(file_hash(path))
