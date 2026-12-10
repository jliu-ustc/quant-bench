def observations(opens):
    for entry, (p0, p1) in enumerate(zip(opens[1:], opens[2:]), start=1):
        origin = entry - 1
        ready = entry + 1
        yield origin, ready, p1 / p0 - 1.


def compute_features(data):
    cutoff = data["as_of"]
    x = data["x"]
    samples = [(x[i], y) for i, ready, y in observations(data["opens"]) if ready <= cutoff]
    window = samples[-3:]
    numerator = sum(feature * label for feature, label in window)
    denominator = 1. + sum(feature ** 2 for feature, label in window)
    return {"forecast": x[cutoff] * numerator / denominator}
