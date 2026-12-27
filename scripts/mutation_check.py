import subprocess
import sys
from pathlib import Path

OUT = Path("ledger/mutation_check_output.txt")

MUTATIONS = [
    {
        "name": "engine: drop the shift(1)",
        "file": "src/causalquant/backtest.py",
        "old": "return (positions.shift(1) * asset_returns).dropna()",
        "new": "return (positions * asset_returns).dropna()",
        "tests": ["tests/test_backtest.py"],
    },
    {
        "name": "costs: use today's position as the held position",
        "file": "src/causalquant/backtest.py",
        "old": "positions.shift(1).fillna(0)",
        "new": "positions.fillna(0)",
        "tests": ["tests/test_backtest.py"],
    },
    {
        "name": "risk overlay: volatility includes today's return",
        "file": "src/causalquant/backtest.py",
        "old": "v = vol[t - 1] if t > 0 else np.nan",
        "new": "v = vol[t]",
        "tests": ["tests/test_backtest.py"],
    },
    {
        "name": "z-score: centered window",
        "file": "src/causalquant/signals.py",
        "old": "roll_mean = prices.rolling(window).mean()",
        "new": "roll_mean = prices.rolling(window, center=True).mean()",
        "tests": ["tests/test_signals.py"],
    },
    {
        "name": "regime flag: use today's volatility, not yesterday's",
        "file": "src/causalquant/signals.py",
        "old": "lagged = vol.shift(1)",
        "new": "lagged = vol",
        "tests": ["tests/test_signals.py"],
    },
    {
        "name": "features: ret1 looks one day ahead",
        "file": "src/causalquant/features.py",
        "old": '"ret1": prices.pct_change(1),',
        "new": '"ret1": prices.pct_change(1).shift(-1),',
        "tests": ["tests/test_features.py"],
    },
    {
        "name": "features: centered volatility",
        "file": "src/causalquant/features.py",
        "old": "return prices.pct_change().rolling(20).std()",
        "new": "return prices.pct_change().rolling(20, center=True).std()",
        "tests": ["tests/test_features.py"],
    },
    {
        "name": "labels: look two days past the horizon",
        "file": "src/causalquant/features.py",
        "old": "for k in range(t + 1, t + horizon + 1):",
        "new": "for k in range(t + 1, t + horizon + 2):",
        "tests": ["tests/test_features.py"],
    },
    {
        "name": "purge: keep every training label",
        "file": "src/causalquant/evaluation.py",
        "old": '(data["t1"] < test_start).to_numpy()',
        "new": "np.ones(len(data), dtype=bool)",
        "tests": ["tests/test_evaluation.py"],
    },
    {
        "name": "walk-forward fit: training reaches into the test block",
        "file": "src/causalquant/evaluation.py",
        "old": "train = rets.iloc[: max(b[i] - embargo, 0)]",
        "new": "train = rets.iloc[: b[i] + 5]",
        "tests": ["tests/test_evaluation.py"],
    },
    {
        "name": "conformal: wrong quantile level",
        "file": "src/causalquant/evaluation.py",
        "old": "k = int(np.ceil((len(scores) + 1) * (1 - alpha)))",
        "new": "k = int(np.ceil((len(scores) + 1) * alpha))",
        "tests": ["tests/test_evaluation.py"],
    },
    {
        "name": "batched engine: drop the shift",
        "file": "src/causalquant/backtest_batch.py",
        "old": "held[..., 1:] = pos[..., :-1]",
        "new": "held[..., 1:] = pos[..., 1:]",
        "tests": ["tests/test_backtest_batch.py"],
    },
]


def pytest_ok(files):
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *files]
    return subprocess.run(cmd, check=False, capture_output=True, text=True).returncode == 0


def src_is_dirty():
    out = subprocess.run(
        ["git", "status", "--porcelain", "src"], check=False, capture_output=True, text=True
    )
    return bool(out.stdout.strip())


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists. Delete it by hand to re-run on purpose.")
    if src_is_dirty():
        raise SystemExit("src/ has uncommitted changes. Commit or stash them first.")
    for m in MUTATIONS:
        if not pytest_ok(m["tests"]):
            raise SystemExit(f"Tests fail BEFORE mutating ({m['tests']}). Fix them first.")
    lines = []
    for m in MUTATIONS:
        path = Path(m["file"])
        original = path.read_bytes()
        text = original.decode("utf-8")
        if text.count(m["old"]) != 1:
            lines.append(f"SKIPPED  {m['name']}: pattern not found exactly once")
            continue
        try:
            path.write_bytes(text.replace(m["old"], m["new"], 1).encode("utf-8"))
            killed = not pytest_ok(m["tests"])
        finally:
            path.write_bytes(original)
        lines.append(f"{'KILLED  ' if killed else 'SURVIVED'} {m['name']}")
        print(lines[-1])
    lines.append(f"Killed {sum(x.startswith('KILLED') for x in lines)} of {len(MUTATIONS)}")
    text = "\n".join(lines)
    with OUT.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    if src_is_dirty():
        raise SystemExit("WARNING: src/ is dirty after the run. Run git diff and restore.")


if __name__ == "__main__":
    main()
