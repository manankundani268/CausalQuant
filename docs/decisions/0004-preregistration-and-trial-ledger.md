# ADR 0004: Write down what you will test before you test it

## The problem (Context)
I have a backtest engine that tells me how much any strategy would have made.
That is dangerous. If I test 20 different window sizes and report only the best
one, I am showing luck and calling it skill. Even if none of my windows have
any real edge, one of them will look good by pure chance. The more I try, the
worse this gets.

This is called **overfitting to the past**, and it is the most common mistake
in strategy research. Most published trading papers fail this check. My project
is built around catching it.

There is a second problem: I have no proof of when I made each decision. I
could always claim I chose the settings before looking, even if I didn't.

## What I chose (Decision)
Two tools, used together.

**Tool 1: the trial ledger (`ledger/trials.csv`).**
Every time I try a setting, I add one row to this file by hand. The columns
are: date, strategy name, all the settings, Sharpe before costs, Sharpe after
costs, max drawdown, and a short note. The row count is my **trial count**.

The trial count goes into the Deflated Sharpe Ratio in Part 4. That formula
asks: given that I tried this many things, how likely is it that the best
result is just luck? Without the ledger, I can't answer honestly.

**Tool 2: the pre-registration file (`docs/protocol/preregistration_v1.md`).**
Before I look at the test period, I commit a file that states:
- What I believe (the hypothesis).
- Which data I will use, identified by its SHA-256 hash.
- What I will try (a fixed list of settings).
- What counts as success or failure.

Git records the commit time. That timestamp is my proof that I didn't choose
the settings after seeing the answer. It is the same idea used in medical
trials, where doctors say what they are testing before they look at the results.

## Why these tools work together
The ledger catches how many things I tried (so the DSR can penalise luck).
The pre-registration catches when I decided (so I can't pretend I always planned
to use the best setting).

Without both, the numbers can be made to look good with no real skill.

## Other choices I did not pick (Alternatives)
- **Keep no record.** Easy, but I can't compute an honest Deflated Sharpe Ratio.
- **A database or automated logger.** More robust but overkill for one project.
  A hand-maintained CSV is visible, auditable, and simple to explain.
- **Commit the ledger once at the end.** The whole point is that the ledger
  grows before you see the final answer. A ledger committed at the end could
  have been written after the fact.

## What gets easier and what gets harder (Consequences)
Easier:
- I can compute the Deflated Sharpe Ratio with a real trial count.
- The commit timestamps prove I didn't tune on the test data.
- An interviewer asking "how do you know this isn't overfitting?" has a
  concrete answer: the ledger has N rows, and the DSR adjusts for that.

Harder:
- I must remember to add a row every time I try something. If I forget,
  the trial count is too low, and the DSR is too optimistic.
- The settings I try must be decided before looking at the test period.
  Tuning on the test period, even once, makes it development data,
  and I would need new unseen data to test again.
- The pre-registration is a commitment. If the results don't pass, I
  report that honestly instead of trying more settings until one works.