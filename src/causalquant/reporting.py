from pathlib import Path

import pandas as pd


def load_ledger(path="ledger/trials.csv"):
    df = pd.read_csv(path)
    df.insert(0, "trial", range(1, len(df) + 1))
    return df


def read_verdicts(folder="ledger"):
    """Every line containing 'verdict' in the saved *_output.txt files."""
    rows = []
    for f in sorted(Path(folder).glob("*_output.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if "verdict" in line.lower():
                rows.append({"file": f.name, "line": line.strip()})
    return pd.DataFrame(rows, columns=["file", "line"])


def summary(ledger):
    s = pd.to_numeric(ledger["sharpe_after_costs"], errors="coerce").dropna()
    return {
        "n_trials": len(ledger),
        "n_with_sharpe": len(s),
        "best_sharpe": float(s.max()) if len(s) else float("nan"),
        "median_sharpe": float(s.median()) if len(s) else float("nan"),
    }
