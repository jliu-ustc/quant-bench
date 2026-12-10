from statistics import pstdev


def stabilize(series):
    floor = .0001
    out = []
    replacement = floor
    for v in reversed(series):
        if v > 0:
            replacement = v
        out.append(max(floor, replacement))
    return out[::-1]


def compute_features(closes):
    result = {}
    for s, prices in closes.items():
        r = [b/a - 1 for a, b in zip(prices, prices[1:])]
        vol = [pstdev(r[end-3:end]) for end in range(3, len(r)+1)]
        result[s] = [None]*3 + stabilize(vol)
    return result
