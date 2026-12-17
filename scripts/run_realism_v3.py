from pathlib import Path

from causalquant.backtest import max_drawdown, sharpe
from causalquant.data.store import load_prices
from causalquant.engine_events import event_pair_net_returns
from causalquant.pairs import pair_net_returns, pair_positions
from causalquant.realism import circuit_days, delay_positions
from causalquant.signals import ols_hedge

DATA = "data/raw/prices_v2.parquet"
OUT = Path("ledger/realism_v3_output.txt")
DEV_END, TEST_START = "2022-12-31", "2023-01-01"


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: the single look is already spent.")

    prices = load_prices(DATA)
    a_all, b_all = prices["HDFCBANK.NS"], prices["ICICIBANK.NS"]
    beta, alpha = ols_hedge(a_all.loc[:DEV_END], b_all.loc[:DEV_END])  # dev only
    pos_all = pair_positions(a_all, b_all, beta, alpha)  # causal, so slicing is safe

    a, b, pos = (x.loc[TEST_START:] for x in (a_all, b_all, pos_all))

    gross = pair_net_returns(a, b, beta, pos, 0, 0, 0)
    net0 = pair_net_returns(a, b, beta, pos, borrow=0.0)
    net = pair_net_returns(a, b, beta, pos)
    delayed = pair_net_returns(a, b, beta, delay_positions(pos, 1))
    ev_gap = (event_pair_net_returns(a, b, beta, pos) - net).abs().max()
    days = circuit_days(prices.loc[TEST_START:])
    h1 = sharpe(net0) - sharpe(net)

    lines = [
        f"beta {beta:.4f} alpha {alpha:.4f}",
        f"gross Sharpe        {sharpe(gross):.3f}",
        f"net, no borrow      {sharpe(net0):.3f}",
        f"net, borrow 0.5%    {sharpe(net):.3f}   maxDD {max_drawdown(net):.3f}",
        f"delay-1 net         {sharpe(delayed):.3f}   maxDD {max_drawdown(delayed):.3f}",
        f"H1 Sharpe cut       {h1:.4f}  -> {'HOLDS' if h1 > 0.1 else 'FAILS'}",
        f"H2 real-data gap    {ev_gap:.2e}",
        f"H3 circuit days     {len(days)}  -> {'HOLDS' if len(days) > 0 else 'FAILS'}",
        f"circuit dates       {[str(d.date()) for d in days]}",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
