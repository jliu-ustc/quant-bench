def move(weights, goal, constraints):
    gross = sum(abs(goal[s] - w) for s, w in weights.items())
    step = min(1., constraints["max_turnover"] / gross) if gross else 1.
    return {s: w + step * (goal[s] - w) for s, w in weights.items()}

def compute_weights(scores, weights, constraints):
    raw = {s: 1 / scores[s] for s in weights}
    total = sum(raw.values())
    goal = {s: min(v / total, constraints["max_weight"]) for s, v in raw.items()}
    return move(weights, goal, constraints)
