# ADR 0014: Break the code on purpose, and check the data still matches

## The problem (Context)
My tests say the code has no look-ahead. A test that cannot fail proves nothing, so I
wanted evidence that the tests notice when a leak is put back. I also wanted to show
that someone else can check my frozen data.

## What I chose (Decision)
| Piece | What it does, in simple words |
|---|---|
| `scripts/mutation_check.py` | Breaks one line of code at a time in 12 ways, runs the related tests, and restores the file. A test failing means the mutant is KILLED. Passing means it SURVIVED. It refuses to run if `src/` has uncommitted changes. |
| `reproduce.py` and `scripts/reproduce.py` | Checks the frozen files against their manifest hashes and, with `--fresh`, compares a new download to the frozen data and reports the difference. It never downloads anything ending after 2025-12-31. |
| `requirements-lock.txt` | The exact package versions used. |

The 12 mutants: drop the shift in the engine, in the costs and in the batched engine;
same-day volatility in the risk overlay and the regime flag; a centered z-score window;
a feature that looks a day ahead; a centered volatility; labels that look past the
horizon; no purge; a walk-forward fit that trains into the test block; a wrong conformal
quantile.

## The result
- One run, made after I had added tests for same-day volatility, killed 10 of 12.
  **Two survived: the purge, and the walk-forward fit training into the test block.**
  No test failed when either was broken, so two of the main leakage defences had no test
  protecting them.
- The survivors were a test gap, not a leak in the real code. My purge test used labels
  shorter than the embargo, so the label-end-date condition never removed a row the
  embargo had not already removed. The walk-forward test only rewrote the far future.
- I added tests for both (labels that all end after the test start, labels that all end
  before it, and a 5-day spike inside the first test days that a correct fit cannot see).
  The final run killed **12 of 12**.
- Reproducibility: both manifest hashes match. A fresh download lines up on every date and
  column. The largest relative price difference is 4.8e-07 (5 stocks) and 6.6e-07 (38
  stocks), and no cell exceeds the 1e-6 tolerance. The 38-stock download needed the loader's
  retry for 8 tickers on its first pass.

## Other choices I did not pick (Alternatives)
- **A mutation-testing package.** I did not check whether one runs on Windows, and a
  30-line script needs no dependency.
- **Publish the Yahoo data.** I did not verify what redistribution allows, so I publish
  hashes and a script that downloads, compares and reports.

## What gets easier and what gets harder (Consequences)
Easier:
- If a leak is put back in one of these 12 places, a test fails.
- Anyone can verify the data hashes, and can measure how far Yahoo has drifted.

Harder, and not solved yet:
- 12 killed mutants show that 12 specific breakages are caught. They do not show the code
  is leak-free. Other breakages are untested.
- The mutants are ones I chose, and I wrote both the code and the tests.
- A mutant can be killed by a test that fails for a different reason. I did not check.
- Fresh downloads drift by up to about 7e-07 relative, so a rerun on new data will not
  reproduce the hashes. Only the frozen files will.
- The check covers the data and the tests. It does not re-run the spent experiments.