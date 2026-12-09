# ADR 0002: Download the prices once, check them, freeze them, and fingerprint them

## The problem (Context)
My prices come from Yahoo Finance through a tool called `yfinance`. I noticed
three things while building:

1. **A column came back completely empty, with no error.** One run gave me
   ICICIBANK with 1486 empty values. The next run gave me normal prices.
   The program did not crash, so I only noticed because I counted the empty
   values myself.
2. **The same download gives slightly different numbers each time.** I compared
   a saved file with a fresh download. The biggest difference was about
   0.0005 rupees, roughly 1 part in 3 million. It is tiny, but it is not zero.
3. **Two runs of my freeze script gave two different file fingerprints.**
   I tested whether saving the same table twice gives the same fingerprint.
   It did. So the fingerprints differed because the downloaded prices differed,
   not because of the file format.

An experiment is only fair if it uses the same data every time. A data source
that changes, or silently fails, breaks that.

## What I chose (Decision)
Download once. Check the data. Save it. Never overwrite it. Write down its
fingerprint.

How each piece works:

| Piece | What it does, in simple words |
|---|---|
| `load_config(path)` | Reads my settings file (stocks and dates). Uses `safe_load`, which can only read plain data and cannot run hidden code. Raises `TypeError` if the file is not shaped like a dictionary. |
| `download_prices(tickers, start, end)` | Asks Yahoo for prices. Uses `auto_adjust=True` so prices are corrected for splits and dividends. Keeps only the `Close` prices: one column per stock, one row per day. |
| `validate_prices(prices)` | The safety guard. Stops the program with a clear message if something is wrong (see the list below). |
| `save_prices(prices, path)` | Saves the table as a parquet file. **Refuses to overwrite** an existing file. Creates the folder if needed. |
| `load_prices(path)` | Reads the parquet file back into a table. |
| `file_hash(path)` | Makes a SHA-256 fingerprint, a 64-letter code for the file. Change one byte and the whole code changes. |
| `scripts/freeze.py` | Runs it all in order: check the file does not exist, download, validate, save, write `data_manifest.yaml`. |
| `scripts/verify_data.py` | Recomputes the file's fingerprint and compares it with the one in `data_manifest.yaml`. Prints OK or MISMATCH. |

What `validate_prices` checks, in order:
1. A column that is completely empty -> "No data for tickers".
2. A column with more than 2% empty days -> "Too much missing data".
3. Repeated dates -> "Duplicate dates".
4. Dates not in order, oldest first -> "Dates are not sorted".
5. Any price that is zero or negative.

It stops loudly. It never quietly fixes anything, because a quiet fix hides a
decision. I also decided never to fill gaps backwards, because that copies
tomorrow's price into today (look-ahead bias).

## Other choices I did not pick (Alternatives)
- **Download again on every run.** Results change a little each time, and an
  empty column can sneak in unnoticed.
- **Save as CSV.** CSV is plain text, so it can lose exact number types and the
  date index. Parquet keeps the table exactly.
- **Save without checking.** Bad data would be frozen forever.
- **Quietly repair bad data.** I would never know what was changed.

## What gets easier and what gets harder (Consequences)
Easier:
- Every experiment uses exactly the same numbers, and I can prove it with the
  fingerprint.
- Bad data stops the program before it reaches the results.
- A saved result can always be traced back to the data that made it.

Harder:
- To refresh the data, I must delete the file by hand. That is on purpose,
  so it is a decision and never an accident.
- The data file is not on GitHub (it is in `.gitignore`). Someone who clones the
  project must download their own copy, and the numbers will be very slightly
  different, so their fingerprint will not match mine.See ADR 0006 for the v2 version of this problem.
- The fingerprint covers the file's bytes. A different version of pandas or
  pyarrow could write different bytes for the same table. I have not tested this.
- Downloading 38 tickers at once showed that the silent empty-column failure is
  random: a different ticker failed on each of three runs. The fix is a retry
  loop in `download_prices`, described in ADR 0006. The loop only retries columns
  that are completely empty. Real gaps and short histories still stop the program
  in `validate_prices`.
- The v2 data file (`data/raw/prices_v2.parquet`) is also in `.gitignore`, so CI
  and anyone who clones the repo cannot check the v2 hash
  (`d7ce6c35…7b9b`). The manifest in `manifests/prices_v2.yaml` records the hash,
  but nothing outside my machine can prove it. This is still the open problem
  above, not solved.