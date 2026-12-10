def orders(scores, constraints):
    selected = sorted(scores, key=lambda name: (-scores[name], name))[:2]
    return {s: min(.4, constraints["max_weight"]) for s in selected}


def compute_weights(scores, weights, constraints):
    basket = orders(scores, constraints)
    delta = {s: basket.get(s, 0.) - old for s, old in weights.items()}
    volume = sum(abs(delta[s]) for s in weights)
    scale = min(1., constraints["max_turnover"] / volume) if volume else 1.
    return {s: old + scale * delta[s] for s, old in weights.items()}
