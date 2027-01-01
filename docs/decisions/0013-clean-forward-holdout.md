# ADR 0013: One look at a year no earlier part had seen

## The problem (Context)
Every earlier result used 2020 to 2025 prices, and 2023 to 2025 had been seen by v1 and
Part 6. Nothing was a clean out-of-sample test. By the end of 2026 a full year of
prices existed that no part of the project had touched.

## What I chose (Decision)
Everything was fixed in `docs/protocol/preregistration_v9.md` before any 2026 price was
downloaded: five frozen strategies, one fit on prices to 2025-12-30 with no retraining,
the same costs and pass rules as before, a benchmark on the same days, and shuffled-label
controls. The 2026 file was saved once, frozen and hashed, and the run script checked
both hashes, refused to run before 2027-01-01, and refused to run twice.

## What happened on the way (deviations, stated plainly)
- **The freeze took three attempts, and none saved anything until the last.** The first
  crashed on a bug in my script (the v2 config groups tickers by sector, so the ticker
  list was a dictionary). The second returned no prices for any stock because my network
  could not reach Yahoo (a DNS error), and `validate_prices` stopped it before saving.
  The third succeeded. The fix for the first bug (`all_tickers`, and a column check against
  the v2 manifest) was committed after the holdout scripts' first commit but before any
  2026 data existed.
- **The last day of the window is missing.** The frozen file has a row for 2026-12-31, but
  all 38 prices on that row are empty, because Yahoo had no prices posted when I downloaded
  at about 01:00 on 2027-01-01. My freeze script checked only that the last index date was
  late enough, and `validate_prices` allowed one empty row in 247 (under its 2% limit).
  I noticed after the run. The run therefore used 245 return days, not the 246 in the
  pre-registered window. This deviates from the pre-registration. The gap hit all five
  strategies and the benchmark equally, and I did not refreeze, because that would change
  the hash the run was checked against.

## The result
245 return days (see above), benchmark Sharpe 0.091. All five strategies: **NO EDGE**.

| Strategy | Sharpe | 95% interval | Exposure (stock-days) |
|---|---|---|---|
| Z-score | -0.395 | [-2.109, 1.847] | 42.1% |
| Boosting | -3.458 | [-4.921, -1.104] | 5.0% |
| Conformal | -2.473 | [-4.181, -0.493] | 5.8% |
| LSTM (median of 5 seeds) | -1.706 | [-3.836, 1.003] | 1.2% |
| TCN (median of 5 seeds) | -1.497 | [-2.918, 0.167] | 5.9% |

The prediction recorded before the run (NO EDGE for all five) held.

## Other choices I did not pick (Alternatives)
- **Retrain during 2026.** More realistic, but it adds fit choices after the data exists.
- **Add strategies after seeing 2026.** That would spend the holdout.
- **Use the daily-job files.** They are not frozen or hashed.
- **Refreeze to get the last day.** It would change the hash after the run, so the
  evidence and the data would no longer match.

## What gets easier and what gets harder (Consequences)
Easier:
- The project now has one clean out-of-sample result, a negative one.
- `freeze_holdout.py` now refuses to freeze a file that contains an all-empty day, so
  this cannot happen silently again.

Harder, and not solved yet:
- The holdout window is one day shorter than pre-registered, and the empty row remains in
  the frozen file.
- About 245 days gives a Sharpe standard error near 1, so the test can fail to reject
  an edge but cannot prove one.
- Five strategies were tested on one year. Conformal is a variant of boosting, so they
  are not independent. The two intervals below zero are not corrected for five looks.
- The shuffled controls were nearly idle for the LSTM (0.000), TCN (0.0% exposure) and
  boosting (0.4%), so rule 3 mostly meant "beat doing nothing" for those three.
- The LSTM's exposure was 1.2% of stock-days, so its Sharpe rests on very few trades.
- The cause of the negative boosting and conformal results is unmeasured.
- The 38 tickers were chosen in 2026 from surviving companies, so survivorship bias remains.
- The holdout is spent. Any new idea needs data from 2027 or later.