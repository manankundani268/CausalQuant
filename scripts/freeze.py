import sys
from pathlib import Path

import yaml

from causalquant.config import all_tickers, load_config
from causalquant.data.loader import download_prices
from causalquant.data.store import file_hash, save_prices
from causalquant.data.validate import validate_prices


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/universe.yaml"
    config = load_config(config_path)
    data_path = Path(config["data"].get("file", "data/raw/prices.parquet"))
    manifest_path = Path(config["data"].get("manifest", "data_manifest.yaml"))

    if data_path.exists() or manifest_path.exists():
        raise SystemExit(
            f"{data_path} or {manifest_path} already exists. "
            "Delete both by hand to refreeze on purpose."
        )

    tickers = all_tickers(config)
    prices = download_prices(tickers, config["data"]["start"], config["data"]["end"])

    not_returned = sorted(set(tickers) - set(prices.columns))
    if not_returned:
        raise SystemExit(f"Tickers not returned by the source: {not_returned}")

    validate_prices(prices)
    save_prices(prices, data_path)

    manifest = {
        "config": config_path,
        "file": data_path.as_posix(),
        "sha256": file_hash(data_path),
        "rows": int(prices.shape[0]),
        "columns": [str(c) for c in prices.columns],
        "first_date": str(prices.index.min().date()),
        "last_date": str(prices.index.max().date()),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    print("Frozen. Hash:", manifest["sha256"])


if __name__ == "__main__":
    main()
