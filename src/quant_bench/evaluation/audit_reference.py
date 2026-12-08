"""Trusted, versioned business rules. Never import the operator's YAML or candidate code here."""
import inspect
from statistics import pstdev


def momentum(closes):
    result = {}
    for symbol, prices in closes.items():
        series = [None] * 3
        for i in range(3, len(prices)):
            window = prices[i-3:i+1]
            series.append(prices[i] / (sum(window) / len(window)) - 1)
        result[symbol] = series
    return result


def volatility(closes):
    result = {}
    for symbol, prices in closes.items():
        changes = [b / a - 1 for a, b in zip(prices, prices[1:])]
        series = [None] * 3
        for i in range(3, len(prices)):
            window = changes[i-3:i]
            series.append(max(pstdev(window), 0.0001))
        result[symbol] = series
    return result


def move(weights, goal, constraints):
    gross = sum(abs(goal[s] - w) for s, w in weights.items())
    step = min(1., constraints["max_turnover"] / gross) if gross else 1.
    return {s: w + step * (goal[s] - w) for s, w in weights.items()}


def ranked(scores, weights, constraints):
    picks = sorted(weights, key=lambda s: (-scores[s], s))[:2]
    goal = {s: min(0.4, constraints["max_weight"]) if s in picks else 0. for s in weights}
    return move(weights, goal, constraints)


def inverse_risk(scores, weights, constraints):
    raw = {s: 1 / scores[s] for s in weights}
    total = sum(raw.values())
    goal = {s: min(v / total, constraints["max_weight"]) for s, v in raw.items()}
    return move(weights, goal, constraints)


RULES = {"momentum-v1": (momentum, ranked), "risk-v1": (volatility, inverse_risk)}


def reference_sources(rule):
    """Materialize a standalone trusted solution for fixture creation and acceptance."""
    feature, allocation = RULES[rule]
    features = "from statistics import pstdev\n\n" + inspect.getsource(feature).replace(
        "def " + feature.__name__ + "(", "def compute_features(")
    strategy = inspect.getsource(move) + "\n" + inspect.getsource(allocation).replace(
        "def " + allocation.__name__ + "(", "def compute_weights(")
    return {"features.py": features, "strategy.py": strategy}


def public_case():
    return {
        "closes": {"AAA": [10, 11, 12, 14, 16, 18, 19, 22],
                   "BBB": [12, 11, 13, 11, 12, 11, 12, 13],
                   "CCC": [9, 10, 10, 11, 10, 9, 8, 7],
                   "DDD": [8, 7, 6, 5, 5, 6, 9, 8]},
        "cutoff": 5, "weights": dict.fromkeys(("AAA", "BBB", "CCC", "DDD"), 0.),
    }
