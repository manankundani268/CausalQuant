from datetime import date
from pathlib import Path

import yaml

from causalquant.config import all_tickers, load_config
from causalquant.data.loader import download_prices
from causalquant.data.store import file_hash, save_prices
from causalquant.data.validate import validate_prices

PATH = Path("data/raw/prices_holdout_2026.parquet")
MANIFEST = Path("manifests/prices_holdout_2026.yaml")


def main():
    if date.today() < date(2027, 1, 1):
        raise SystemExit("Not before 2027-01-01: the year is not over yet.")
    if PATH.exists() or MANIFEST.exists():
        raise SystemExit("Holdout file or manifest exists. Delete by hand to refreeze on purpose.")
    cfg = load_config("configs/universe_v2.yaml")
    expected = load_config(cfg["data"]["manifest"])["columns"]
    prices = download_prices(all_tickers(cfg), "2025-12-31", "2027-01-01")
    validate_prices(prices)
    empty_days = prices.index[prices.isna().all(axis=1)]
    if len(empty_days):
        raise SystemExit(
            f"Days with no prices for any stock: {[str(d.date()) for d in empty_days]}"
        )
    odd = sorted(set(prices.columns) ^ set(expected))
    if odd:
        raise SystemExit(f"Columns differ from the v2 file: {odd}")
    prices = prices[expected]  # same column order as the v2 file, so the join works
    first, last = prices.index.min().date(), prices.index.max().date()
    if str(first) != "2025-12-31":
        raise SystemExit(f"First date is {first}, expected 2025-12-31.")
    if last < date(2026, 12, 28):
        raise SystemExit(f"Last date is {last}: the year looks incomplete.")
    save_prices(prices, PATH)
    manifest = {
        "file": PATH.as_posix(),
        "sha256": file_hash(PATH),
        "rows": int(prices.shape[0]),
        "columns": [str(c) for c in prices.columns],
        "first_date": str(first),
        "last_date": str(last),
    }
    MANIFEST.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print("Frozen. Hash:", manifest["sha256"], "rows:", manifest["rows"], "last:", last)


if __name__ == "__main__":
    main()
