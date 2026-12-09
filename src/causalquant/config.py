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
    tickers = config["tickers"]
    if isinstance(tickers, dict):
        return [t for group in tickers.values() for t in group]
    return list(tickers)


def sector_map(config):
    return {t: sector for sector, group in config["tickers"].items() for t in group}
