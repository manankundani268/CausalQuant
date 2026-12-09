import sys

from causalquant.config import load_config
from causalquant.data.store import file_hash

manifest = load_config(sys.argv[1] if len(sys.argv) > 1 else "data_manifest.yaml")
actual = file_hash(manifest["file"])
if actual != manifest["sha256"]:
    raise SystemExit(f"MISMATCH: expected {manifest['sha256']}, got {actual}")
print("OK: data file matches the manifest.")
