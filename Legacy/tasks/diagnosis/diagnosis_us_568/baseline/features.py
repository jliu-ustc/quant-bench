from statistics import pstdev

def compute_features(closes):
    result = {}
    for symbol, prices in closes.items():
        changes = [b / a - 1 for a, b in zip(prices, prices[1:])]
        series = [None] * 3
        for i in range(3, len(prices)):
            window = changes[i-3:i]
            series.append(max(pstdev(window), 0.0001))
        result[symbol] = series
    return result
