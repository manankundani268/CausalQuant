import json
import os
from pathlib import Path

import pandas as pd

from causalquant.paper import equity, rebalance

LIVE = Path(os.environ.get("LIVE_DIR", "live"))
CAPITAL = 1_000_000.0


def main():
    signals_path, prices_path = LIVE / "signals.csv", LIVE / "prices.csv"
    if not signals_path.exists() or not prices_path.exists():
        print("No signals yet.")
        return
    signals = pd.read_csv(signals_path, parse_dates=["date"])
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True).sort_index()
    state_path = LIVE / "paper_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"last_signal_date": None, "cash": CAPITAL, "shares": {}}
    slot = CAPITAL / prices.shape[1]
    order_rows, equity_rows = [], []
    for day in sorted(signals["date"].unique()):
        day = pd.Timestamp(day)
        if state["last_signal_date"] and str(day.date()) <= state["last_signal_date"]:
            continue
        later = prices.index[prices.index > day]
        if len(later) == 0:
            break  # fill at the next close, which does not exist yet
        fill_day = later[0]
        target = signals[signals["date"] == day].set_index("ticker")["position"].to_dict()
        px = prices.loc[fill_day].to_dict()
        state["shares"], state["cash"], orders = rebalance(
            state["shares"], state["cash"], target, px, slot
        )
        for ticker, side, qty, price, status in orders:
            order_rows.append((day.date(), fill_day.date(), ticker, side, qty, price, status))
        equity_rows.append((fill_day.date(), equity(state["shares"], state["cash"], px)))
        state["last_signal_date"] = str(day.date())
    if order_rows:
        cols = ["signal_date", "fill_date", "ticker", "side", "qty", "price", "status"]
        orders_path = LIVE / "paper_orders.csv"
        pd.DataFrame(order_rows, columns=cols).to_csv(
            orders_path, mode="a", header=not orders_path.exists(), index=False
        )
    if equity_rows:
        equity_path = LIVE / "paper_equity.csv"
        pd.DataFrame(equity_rows, columns=["date", "equity"]).to_csv(
            equity_path, mode="a", header=not equity_path.exists(), index=False
        )
    state_path.write_text(json.dumps(state), encoding="utf-8")
    print(f"Processed through {state['last_signal_date']}.")


if __name__ == "__main__":
    main()
