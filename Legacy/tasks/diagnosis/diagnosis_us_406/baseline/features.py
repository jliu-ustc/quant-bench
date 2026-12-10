from statistics import pstdev


def stabilize(series):
    floor = .0001
    return [max(v, floor) for v in series]


def compute_features(closes):
    result = {}
    for s, prices in closes.items():
        r = [b/a - 1 for a, b in zip(prices, prices[1:])]
        vol = [pstdev(r[end-3:end]) for end in range(3, len(r)+1)]
        result[s] = [None]*3 + stabilize(vol)
    return result
