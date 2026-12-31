import sys
from pathlib import Path

from causalquant.config import all_tickers, load_config
from causalquant.data.loader import download_prices
from causalquant.data.store import load_prices
from causalquant.reproduce import check_manifest, compare_prices

PAIRS = [
    ("configs/universe.yaml", "data_manifest.yaml"),
    ("configs/universe_v2.yaml", "manifests/prices_v2.yaml"),
]


def main():
    for _, manifest in PAIRS:
        print(check_manifest(manifest))
    for f in sorted(Path("ledger").glob("*_output.txt")):
        print(f"saved output present: {f.name}")
    if "--fresh" not in sys.argv:
        print("Add --fresh to compare a new download with the frozen files.")
        return
    for config_path, manifest in PAIRS:
        cfg = load_config(config_path)["data"]
        if str(cfg["end"]) > "2025-12-31":
            raise SystemExit(f"{config_path} ends after 2025-12-31. Refusing to download.")
        frozen = load_prices(load_config(manifest)["file"])
        tickers = all_tickers(load_config(config_path))
        fresh = download_prices(tickers, str(cfg["start"]), str(cfg["end"]))
        print(config_path, compare_prices(frozen, fresh))


if __name__ == "__main__":
    main()
