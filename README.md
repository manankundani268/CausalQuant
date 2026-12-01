# CausalQuant

A research project on statistical arbitrage for Indian equities, built to be
leakage-proof and honestly evaluated. Work in progress.

## Status
Part 1 (foundation and data) complete. Next: backtest engine.

## Setup
```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Data
Prices are downloaded once and frozen, never re-downloaded mid-experiment.
```
python scripts/freeze.py        # downloads, validates, saves, writes data_manifest.yaml
python scripts/verify_data.py   # checks the file still matches its recorded hash
```

## Tests
```
pytest
ruff check .
```

## Known limitations
- The current universe is 5 large, successful NSE stocks, so it has survivorship bias.
- Prices come from Yahoo Finance via yfinance and can be revised by the source.