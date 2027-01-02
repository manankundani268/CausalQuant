import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from causalquant.config import all_tickers, load_config
from causalquant.data.loader import download_prices
from causalquant.data.validate import validate_prices
from causalquant.signals import zscore_positions

START_DATE = date(2027, 1, 2)
LIVE = Path(os.environ.get("LIVE_DIR", "live"))
LOOKBACK_DAYS = 120  # fixed: the z-score rule has memory, so its start date is part of the rule


def main():
    today = date.today()
    if today < START_DATE:
        print(f"Before {START_DATE}: the daily job does nothing.")
        return
    LIVE.mkdir(parents=True, exist_ok=True)
    tickers = all_tickers(load_config("configs/universe_v2.yaml"))
    start = (today - timedelta(days=LOOKBACK_DAYS)).isoformat()
    prices = download_prices(tickers, start, (today + timedelta(days=1)).isoformat())
    empty = prices.index[prices.isna().all(axis=1)]
    if len(empty):
        print(f"Dropping days with no prices: {[str(d.date()) for d in empty]}")
        prices = prices.dropna(how="all")
    validate_prices(prices)
    last = prices.index.max()
    if last.date() < today - timedelta(days=5):
        raise SystemExit(f"Stale data: last price is {last.date()}")

    positions = prices.apply(lambda c: zscore_positions(c, window=20, entry=-1.0, exit_=0.0))
    signals_path = LIVE / "signals.csv"
    old = pd.read_csv(signals_path, parse_dates=["date"]) if signals_path.exists() else None
    if old is None or last not in set(old["date"]):
        rows = pd.DataFrame(
            {"date": last, "ticker": prices.columns, "position": positions.loc[last].values}
        )
        rows.to_csv(signals_path, mode="a", header=old is None, index=False)

    prices_path = LIVE / "prices.csv"
    if prices_path.exists():
        prev = pd.read_csv(prices_path, index_col=0, parse_dates=True)
        prices = prev.combine_first(prices)  # old values win: history is never revised
    prices.sort_index().to_csv(prices_path)
    print(f"Signals written for {last.date()}.")


if __name__ == "__main__":
    main()
