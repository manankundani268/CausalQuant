import hashlib
from pathlib import Path

import pandas as pd


def save_prices(prices: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists...")
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(path)


def load_prices(path: str | Path) -> pd.DataFrame:
    data = pd.read_parquet(path)
    return data


def file_hash(path: str | Path) -> str:

    content = Path(path).read_bytes()
    return hashlib.sha256(content).hexdigest()
