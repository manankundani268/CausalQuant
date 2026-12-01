from pathlib import Path

import yaml

from causalquant.config import load_config
from causalquant.data.loader import download_prices
from causalquant.data.store import file_hash, save_prices
from causalquant.data.validate import validate_prices

CONFIG_PATH = "configs/universe.yaml"
DATA_PATH = Path("data/raw/prices.parquet")
MANIFEST_PATH = Path("data_manifest.yaml")


def main() -> None:
    # Check first, so an accidental re-run never touches the network
    if DATA_PATH.exists():
        raise SystemExit(
            f"{DATA_PATH} is already frozen. Delete it by hand to refreeze on purpose."
        )

    config = load_config(CONFIG_PATH)
    prices = download_prices(config["tickers"], config["data"]["start"], config["data"]["end"])
    validate_prices(prices)
    save_prices(prices, DATA_PATH)

    manifest = {
        "file": DATA_PATH.as_posix(),
        "sha256": file_hash(DATA_PATH),
        "rows": int(prices.shape[0]),
        "columns": [str(c) for c in prices.columns],
        "first_date": str(prices.index.min().date()),
        "last_date": str(prices.index.max().date()),
    }
    MANIFEST_PATH.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print("Frozen. Hash:", manifest["sha256"])


if __name__ == "__main__":
    main()
