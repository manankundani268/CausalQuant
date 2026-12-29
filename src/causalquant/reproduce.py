from pathlib import Path

import numpy as np
import pandas as pd

from causalquant.config import load_config
from causalquant.data.store import file_hash


def check_manifest(manifest_path):
    """Compare a frozen file's current hash with the one in its manifest."""
    manifest = load_config(manifest_path)
    path = Path(manifest["file"])
    result = {"manifest": str(manifest_path), "expected": manifest["sha256"], "actual": None}
    if not path.exists():
        return {**result, "status": "missing"}
    actual = file_hash(path)
    return {
        **result,
        "actual": actual,
        "status": "ok" if actual == manifest["sha256"] else "MISMATCH",
    }


def compare_prices(frozen, fresh, rel_tol=1e-6):
    """How far a fresh download is from the frozen file. Reports, never asserts."""
    dates = frozen.index.intersection(fresh.index)
    cols = [c for c in frozen.columns if c in fresh.columns]
    a, b = frozen.loc[dates, cols], fresh.loc[dates, cols]
    rel = ((a - b).abs() / a.abs()).to_numpy().ravel()
    rel = rel[~np.isnan(rel)]
    return {
        "dates_only_in_frozen": len(frozen.index.difference(fresh.index)),
        "dates_only_in_fresh": len(fresh.index.difference(frozen.index)),
        "columns_only_in_frozen": sorted(set(frozen.columns) - set(fresh.columns)),
        "cells_compared": int(rel.size),
        "max_rel_diff": float(rel.max()) if rel.size else float("nan"),
        "share_over_tol": float((rel > rel_tol).mean()) if rel.size else float("nan"),
    }


def join_prices(v2, holdout):
    """Stitch the frozen v2 prices to the frozen 2026 file. Refuses anything odd."""
    if list(v2.columns) != list(holdout.columns):
        raise ValueError("v2 and holdout columns differ")
    if holdout.index.min() <= v2.index.max():
        raise ValueError("holdout overlaps the v2 prices")
    gap = (holdout.index.min() - v2.index.max()).days
    if gap > 5:
        raise ValueError(f"{gap}-day gap between v2 and holdout")
    return pd.concat([v2, holdout])
