from datetime import date
from pathlib import Path

import yaml

from causalquant.config import load_config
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
    tickers = load_config("configs/universe_v2.yaml")["tickers"]
    prices = download_prices(tickers, "2025-12-31", "2027-01-01")
    validate_prices(prices)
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
