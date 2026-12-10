def normalize(raw, ceiling):
    total = sum(raw.values())
    weights = {s: v / total for s, v in raw.items()}
    goal = {s: min(v, ceiling) for s, v in weights.items()}
    return goal


def compute_weights(scores, weights, constraints):
    raw = {s: 1 / v for s, v in scores.items()}
    goal = normalize(raw, constraints["max_weight"])
    gross = sum(abs(goal[s]-w) for s, w in weights.items())
    step = min(1., constraints["max_turnover"]/gross) if gross else 1.
    return {s: w + step*(goal[s]-w) for s, w in weights.items()}
