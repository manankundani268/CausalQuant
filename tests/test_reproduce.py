import numpy as np
import pandas as pd
import yaml

from causalquant.data.store import file_hash
from causalquant.reproduce import check_manifest, compare_prices


def prices(seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    return pd.DataFrame(100 + rng.normal(size=(10, 2)), index=idx, columns=["A", "B"])


def write_manifest(tmp_path, data_path, sha):
    manifest = tmp_path / "m.yaml"
    manifest.write_text(yaml.safe_dump({"file": str(data_path), "sha256": sha}), encoding="utf-8")
    return manifest


def test_identical_prices_have_zero_difference():
    p = prices()
    out = compare_prices(p, p.copy())
    assert out["max_rel_diff"] == 0.0
    assert out["share_over_tol"] == 0.0
    assert out["cells_compared"] == 20


def test_a_small_revision_is_counted():
    p = prices()
    q = p.copy()
    q.iloc[3, 1] *= 1.001
    out = compare_prices(p, q)
    assert out["share_over_tol"] == 1 / 20
    assert abs(out["max_rel_diff"] - 0.001) < 1e-9


def test_missing_dates_and_columns_are_reported():
    p = prices()
    out = compare_prices(p, p.iloc[2:].drop(columns="B"))
    assert out["dates_only_in_frozen"] == 2
    assert out["columns_only_in_frozen"] == ["B"]
    assert out["cells_compared"] == 8


def test_manifest_ok_then_mismatch_after_tampering(tmp_path):
    data = tmp_path / "data.bin"
    data.write_bytes(b"abc")
    manifest = write_manifest(tmp_path, data, file_hash(data))
    assert check_manifest(manifest)["status"] == "ok"
    data.write_bytes(b"abd")
    assert check_manifest(manifest)["status"] == "MISMATCH"


def test_manifest_with_missing_file(tmp_path):
    manifest = write_manifest(tmp_path, tmp_path / "gone.bin", "0" * 64)
    assert check_manifest(manifest)["status"] == "missing"
