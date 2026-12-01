# ADR 0001: Keep code in a "src" folder, and let the parts only look one way

## The problem (Context)
This project has many jobs: get prices, make signals, run a strategy, test it,
and measure the results. If all the code sits in one big file, it is like one
messy toy box. You cannot find anything, and one small change can break
something far away.

## What I chose (Decision)
I made two simple rules.

**Rule 1: all real code lives in `src/causalquant/`.**
- `src/causalquant/` holds the code.
- `tests/` holds the tests.
- `scripts/` holds small programs I run by hand (freeze, verify, explore).
- `configs/` holds settings files (like the list of stocks).

I install my project with `pip install -e .` so Python can find it from
anywhere. That means my tests and scripts import my code the same way any
other person would, and packaging mistakes show up early.

**Rule 2: parts only look one way, like water flowing downhill.**

```
config  ->  data  ->  signals  ->  strategies  ->  backtest  ->  evaluation  ->  reporting
```

A later part may use an earlier part. An earlier part must never use a later
part. For example, `data` can never import `backtest`.

So far I have built only the first two boxes: `config` and `data`.

## Why this matters for THIS project
This project is about catching look-ahead bias (a strategy secretly using
tomorrow's information). The one-way rule helps:
- Signals only make numbers. They never decide when a trade happens.
- Only the backtest engine decides the timing (it shifts positions by one day).
- Evaluation only receives a list of returns, so it cannot peek at anything else.

Each part has one job, so it is easy to check the part that matters.

## Other choices I did not pick (Alternatives)
- **One big file.** Fast at the start, but impossible to test and explain later.
- **Folders that import each other freely.** This creates tangled code and
  "circular imports" (A needs B, B needs A, and Python gets stuck).
- **Code in the main folder, with no `src`.** Python can then import code that
  is not properly installed, which hides mistakes.

## What gets easier and what gets harder (Consequences)
Easier:
- Finding code: "where is the price loader?" -> `src/causalquant/data/loader.py`.
- Testing one part alone.
- Explaining the project, because the folders tell the story.

Harder:
- More files and folders for small things.
- I must remember to put new code in the right folder.
- Right now nothing in the computer enforces the one-way rule. It is a promise
  I keep myself. Later I could add a tool that checks it.