def circuit_days(prices, band=0.20):
    """Dates where any stock's close-to-close move is at or beyond the band.

    Lower bound: intraday circuits that recover by the close are missed.
    """
    moves = prices.pct_change().abs()
    return moves.index[(moves >= band).any(axis=1)]


def delay_positions(positions, days=1):
    """Hold each decision `days` later. Earliest days are flat."""
    if days < 0:
        raise ValueError("days must be >= 0")
    return positions.shift(days).fillna(0.0)
