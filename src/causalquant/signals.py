def zscore(prices, window):
    roll_mean = prices.rolling(window).mean()
    roll_std = prices.rolling(window).std()
    return (prices - roll_mean) / roll_std
