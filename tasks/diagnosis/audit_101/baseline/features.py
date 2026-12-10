from statistics import pstdev

def compute_features(closes):
    result = {}
    for symbol, prices in closes.items():
        series = [None] * 3
        for i in range(3, len(prices)):
            window = prices[i-3:i+1]
            series.append(prices[i] / (sum(window) / len(window)) - 1)
        result[symbol] = series
    return result
