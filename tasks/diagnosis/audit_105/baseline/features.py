from statistics import quantiles


def upper_bound(values):
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=10, method="inclusive")[8]


def compute_features(closes):
    result = {}
    for symbol, p in closes.items():
        raw = [p[i] / (sum(p[i-3:i+1]) / 4) - 1 for i in range(3, len(p))]
        series = [None] * 3
        for i, momentum in enumerate(raw):
            distribution = raw[:i+1]
            series.append(min(momentum, upper_bound(distribution)))
        result[symbol] = series
    return result
