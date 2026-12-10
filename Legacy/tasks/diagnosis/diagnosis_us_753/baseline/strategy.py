def risk_vector(state):
    layout = state["previous"]
    active = list(state["weights"])
    if len(layout) != len(active):
        layout = active
    return [state["risk"][key] for key in layout]


def build_targets(forecast, symbols, vols, cap):
    if forecast <= 0:
        return dict.fromkeys(symbols, 0.)
    precision = [1./v for v in vols]
    total = sum(precision)
    targets = [min(v/total, cap) for v in precision]
    return dict(zip(symbols, targets))


def compute_weights(signal, state, constraints):
    positions = state["weights"]
    risk = risk_vector(state)
    goal = build_targets(signal["forecast"], list(positions), risk, constraints["max_weight"])
    volume = sum(abs(goal[s] - v) for s, v in positions.items())
    step = min(1., constraints["max_turnover"]/volume) if volume else 0.
    return {s: v + step*(goal[s]-v) for s, v in positions.items()}
