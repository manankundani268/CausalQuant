from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:

    config_path = Path(path)

    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML root to be a dictionary, got {type(data).__name__}")

    return data


def all_tickers(config):
    """Flat sorted list of tickers, whether the YAML groups them by sector or not."""
    tickers = config["tickers"]
    if isinstance(tickers, dict):
        tickers = [t for group in tickers.values() for t in group]
    return sorted(set(tickers))


def sector_map(config):
    return {t: sector for sector, group in config["tickers"].items() for t in group}
