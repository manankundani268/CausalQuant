# ADR 0006: Retry tickers that come back empty, then freeze the 38-stock universe

## The problem (Context)
Part 5 needs a bigger universe: 38 NSE stocks in 7 sectors (`configs/universe_v2.yaml`).
Downloading 38 tickers at once exposed the same silent failure from ADR 0002
(the empty ICICIBANK column), now at a larger scale.

I ran `scripts/check_universe.py` three times on the same config:

| Run | Ticker that came back 100% empty |
|---|---|
| 1 | SBIN.NS |
| 2 | ULTRACEMCO.NS |
| 3 | HDFCBANK.NS |

Each time, yfinance printed "possibly delisted; no price data found". That
message is only yfinance's generic wording for any failed fetch. A stock that
is really delisted fails on every run, always the same ticker. Here a
different, large, liquid stock failed each time, so the failures are random
(transient). A fourth run, after the fix, returned all 38 tickers.

Two bad options:
- Drop the failing ticker. Then a network glitch decides which stocks are in
  my universe, and the result cannot be reproduced.
- Re-run by hand until a run looks clean. That is luck, not a process.

## What I chose (Decision)
Retry inside the data layer, and keep the safety guard exactly as it was.

`download_prices(tickers, start, end, retries=3, wait=2.0)` in
`src/causalquant/data/loader.py`:
1. Download all tickers once (`_fetch`).
2. Find columns that are completely empty.
3. Wait, then download only those tickers again, and copy the results into
   the table.
4. Repeat up to `retries` times, or stop early when nothing is empty.
5. If a column is still empty after the last retry, return the table as it is.
   `validate_prices` then raises "No data for tickers", so a real failure is
   never frozen.

The download is in its own small function (`_fetch`) so the tests can replace
it with a fake and never touch the internet.

**The rule for the three kinds of bad data:**

| Problem | Retry? | Why |
|---|---|---|
| Column completely empty | Yes | Seen to be random: a different ticker failed on each run |
| Too much missing data (over 2%) | No | A real fact about the stock; a retry gives the same gaps |
| Too-short history | No | A stock listed after 2020 has no earlier prices; a retry cannot invent them |

Only the first is retried. The other two are real facts about the data, so
`validate_prices` stops the program and I decide what to do, with a written
reason for every ticker I drop.

**The v2 freeze.** After the loader was fixed and tested, I ran
`python scripts/freeze.py configs/universe_v2.yaml`.
- Data: `data/raw/prices_v2.parquet`
- Manifest: `manifests/prices_v2.yaml`, separate from `data_manifest.yaml`,
  so the v1 hash is untouched.
- Hash: `d7ce6c35a2182e8d99c7343f78282a3c2c09e7d3567fc85b673dcc0e684c7b9b`
- `scripts/verify_data.py manifests/prices_v2.yaml` printed OK.

## How I know it works (the tests)
`tests/test_loader.py`, with a fake `_fetch`:
- First call returns one empty column, second call returns good data. The final
  table has no empty column, and only the empty ticker was fetched again.
- The fake always returns an empty column. The function stops, the column is
  still empty (so the validator will catch it), and `_fetch` was called
  4 times: 1 first download + 3 retries.

Full suite: 61 tests pass. Not done yet: the break-on-purpose check (delete the
`break` line and see which test fails).

## Other choices I did not pick (Alternatives)
- **Drop the ticker that fails.** A glitch would pick my universe, and the
  survivorship bias gets worse.
- **Re-run by hand until clean.** Not repeatable, and it hides how often it fails.
- **Retry everything, including missing days.** A retry cannot fix a real gap,
  and it could hide a problem that should stop the program.
- **Fill empty columns with guesses.** Never. A quiet fix hides a decision
  (same reason as ADR 0002).
- **Retry inside `freeze.py`.** The loader owns "get prices" (ADR 0001), and it
  is easier to test there.

## What gets easier and what gets harder (Consequences)
Easier:
- A random yfinance failure no longer stops the freeze or changes the universe.
- A real failure still stops loudly, because `validate_prices` is unchanged.
- The retry logic is tested without the internet.

Harder, and not solved yet:
- The retry only looks for columns that are 100% empty. A column that comes
  back half empty is not retried, and is handled by the 2% rule in
  `validate_prices`.
- Downloads drift slightly between runs (ADR 0002). A retried ticker comes from
  a different download than the rest of the table. The difference is about
  1 part in 3 million, but it is not zero. Once frozen, it does not matter, but
  the frozen file cannot be rebuilt exactly.
- `wait` is a fixed 2 seconds. If Yahoo is down for longer, all retries fail and
  I re-run by hand.
- `freeze.py` guards the data file against overwriting, but not the manifest.
  Today the manifest path is new, so it is safe. A wrong `data.manifest` key
  in a config would overwrite another manifest silently.
- The v2 parquet is gitignored, so CI and anyone who clones the repo cannot
  check the v2 hash. This is the open problem from ADR 0002, still not solved.
- The universe is still today's large, successful companies: survivorship bias.
  Retrying does not change that.