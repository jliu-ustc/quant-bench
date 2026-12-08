"""Reference strategies for replay and attribution only."""
def legacy_inputs(close):
    return close.pct_change(fill_method=None), -close.pct_change(5, fill_method=None)


def equal_weight(day, account, limits, signals):
    weights = account["weights"]
    goal = min(1 / len(weights), limits["max_weight"])
    gap = sum(abs(goal - w) for w in weights.values())
    fraction = min(1, limits["max_turnover"] / gap) if gap else 1
    return {symbol: w + fraction * (goal - w) for symbol, w in weights.items()}
