from causalquant.data.store import load_prices
from causalquant.signals import pair_survival, scan_pairs, select_pairs

prices = load_prices("data/raw/prices_v2.parquet")
formation = prices.loc[:"2022-12-31"]
trading = prices.loc["2023-01-01":"2025-12-30"]

scan = scan_pairs(formation)
selected = select_pairs(scan, q=0.05)
print(f"tested {len(scan)} pairs, selected {len(selected)}")
print(selected)

survival = pair_survival(formation, trading, selected)
print(survival)
