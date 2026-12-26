import sys
from datetime import date, timedelta
from pathlib import Path

import yaml
import yfinance as yf

from causalquant.data.store import file_hash, save_prices
from causalquant.data.validate import validate_prices

TICKERS = ["RELIANCE.NS", "HDFCBANK.NS", "INFY.NS"]
END = date(2025, 12, 31)  # never touch 2026: that year is the Part 12a holdout


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    interval = arg("--interval", "1h")
    days = int(arg("--days", "720"))
    start = max(END - timedelta(days=days), date.today() - timedelta(days=days))
    data = yf.download(
        TICKERS, start=start.isoformat(), end=END.isoformat(), interval=interval, auto_adjust=True
    )
    if data is None or data.empty:
        raise SystemExit(f"No {interval} data for {start} to {END}. Feasibility: NO.")
    prices = data["Close"]
    validate_prices(prices, max_missing=0.05)
    span_days = (prices.index.max() - prices.index.min()).days
    per_day = prices.groupby(prices.index.date).size().median()
    print(f"interval {interval}: {len(prices)} bars, {span_days} calendar days")
    print(f"first {prices.index.min()}, last {prices.index.max()}, median bars/day {per_day}")
    print(f"missing share per ticker: {prices.isna().mean().round(4).to_dict()}")
    print(f"Feasible for a year-long test (>= 365 days): {span_days >= 365}")

    path = Path(f"data/raw/intraday_{interval}.parquet")
    save_prices(prices, path)  # refuses to overwrite
    manifest = {
        "file": path.as_posix(),
        "sha256": file_hash(path),
        "rows": len(prices),
        "columns": [str(c) for c in prices.columns],
        "first": str(prices.index.min()),
        "last": str(prices.index.max()),
    }
    Path(f"manifests/intraday_{interval}.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print("Frozen. Hash:", manifest["sha256"])


if __name__ == "__main__":
    main()
