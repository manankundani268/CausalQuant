# CausalQuant

A research project on statistical arbitrage for Indian equities, built to be
leakage-proof and honestly evaluated. Work in progress.

## Status
Parts 1 and 2 complete (data and backtest engine). Next: signals.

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

## Backtest engine
`src/causalquant/backtest.py` turns daily positions into returns after Indian
delivery costs. A position decided at the close of day t earns the return of day t+1.
Equal-weight buy-and-hold of the 5 test stocks (zero costs) is the benchmark: Sharpe 0.89,
max drawdown -41%.

Limits: assumes trading at the close, long-only (no shorting in cash delivery),
no rebalancing costs, and a 5-stock universe of today's large companies
(survivorship bias).

## Leakage museum
Four common leaks, with measured fake Sharpe on 50 random zero-drift paths:

| Signal | Honest Sharpe | Leaky Sharpe | Fake gain |
|---|---|---|---|
| Centered z-score | 0.03 | 3.94 | +3.91 |
| filtfilt smoother | 0.00 | 4.48 | +4.48 |
| Kalman smoother | 0.00 | 4.44 | +4.44 |
| Whole-history mean | 0.03 | 0.22 | +0.19 |

Each leaky signal is caught by the causality test.