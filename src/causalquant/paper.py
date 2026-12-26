import math


def rebalance(shares, cash, target, prices, slot_value, buy_cost=0.0012, sell_cost=0.0010):
    """Move holdings to target (ticker -> 0 or 1) at the given prices.

    Each stock gets a fixed slot_value. Sells run first. A buy is rejected if cash is short.
    Returns (new_shares, new_cash, orders).
    """
    new = dict(shares)
    orders = []
    wanted = {}
    for ticker, price in prices.items():
        if price is None or math.isnan(price):
            continue
        wanted[ticker] = math.floor(slot_value * float(target.get(ticker, 0.0)) / price)
    for ticker in sorted(wanted):
        delta = wanted[ticker] - new.get(ticker, 0)
        if delta < 0:
            qty = -delta
            cash += qty * prices[ticker] * (1 - sell_cost)
            new[ticker] = new.get(ticker, 0) - qty
            orders.append((ticker, "sell", qty, prices[ticker], "filled"))
    for ticker in sorted(wanted):
        delta = wanted[ticker] - new.get(ticker, 0)
        if delta > 0:
            need = delta * prices[ticker] * (1 + buy_cost)
            if need > cash + 1e-9:
                orders.append((ticker, "buy", delta, prices[ticker], "rejected_cash"))
                continue
            cash -= need
            new[ticker] = new.get(ticker, 0) + delta
            orders.append((ticker, "buy", delta, prices[ticker], "filled"))
    return new, cash, orders


def equity(shares, cash, prices):
    total = cash
    for ticker, qty in shares.items():
        price = prices.get(ticker)
        if qty and price is not None and not math.isnan(price):
            total += qty * price
    return total
