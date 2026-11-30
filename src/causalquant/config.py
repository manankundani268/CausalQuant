from pathlib import Path
import yaml
from typing import Any

def load_config(path: str | Path) -> dict[str,Any]:

  config_path = Path(path)

  with config_path.open("r",encoding = "utf-8") as file:
    data = yaml.safe_load(file) or {}

  if not isinstance(data, dict):
    raise ValueError(
        f"Expected YAML root to be a dictionary, got {type(data).__name__}"
    )

  return data

