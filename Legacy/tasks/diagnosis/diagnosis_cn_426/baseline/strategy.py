def move(weights, goal, constraints):
    gross = sum(abs(goal[s] - w) for s, w in weights.items())
    step = min(1., constraints["max_turnover"] / (gross / 2)) if gross else 1.
    return {s: w + step * (goal[s] - w) for s, w in weights.items()}

def compute_weights(scores, weights, constraints):
    picks = sorted(weights, key=lambda s: (-scores[s], s))[:2]
    goal = {s: min(0.4, constraints["max_weight"]) if s in picks else 0. for s in weights}
    return move(weights, goal, constraints)
