def normalize(raw, ceiling):
    total = sum(raw.values())
    weights = {s: v / total for s, v in raw.items()}
    goal = {s: min(v, ceiling) for s, v in weights.items()}
    free = {s for s in goal if goal[s] < ceiling}
    while free and sum(goal.values()) < 1 - 1e-12:
        budget = 1. - sum(v for s, v in goal.items() if s not in free)
        basis = sum(raw[s] for s in sorted(free))
        for s in free:
            goal[s] = min(ceiling, budget * raw[s] / basis)
        free = {s for s in free if goal[s] < ceiling}
    return goal


def compute_weights(scores, weights, constraints):
    raw = {s: 1 / v for s, v in scores.items()}
    goal = normalize(raw, constraints["max_weight"])
    gross = sum(abs(goal[s]-w) for s, w in weights.items())
    step = min(1., constraints["max_turnover"]/gross) if gross else 1.
    return {s: w + step*(goal[s]-w) for s, w in weights.items()}
