"""Deterministic portfolio controls. This source also runs unchanged as a CPU strategy bundle."""
import numpy as np


def allocate(method, as_of_date, history, portfolio, constraints, signals):
    symbols = sorted(portfolio["weights"])
    current = np.array([portfolio["weights"][s] for s in symbols])
    n = len(symbols)
    cap = constraints["max_weight"]
    free = max(0., 1. - sum(portfolio.get("exit_weights", {}).values()))
    if method == "cash":
        desired = np.zeros(n)
    elif method in ("equal", "timing"):
        gross = free
        if method == "timing":
            # A positive full-pool mean holds the benchmark; otherwise stay in cash.
            gross *= float(np.mean([signals[s] for s in symbols]) > 0)
        desired = np.full(n, min(cap, gross/n))
    else:
        predictions = np.array([signals[s] for s in symbols])
        order = np.argsort(-predictions, kind="stable")
        count = max(1, int(np.ceil(0.10*n)))
        selection = order[:count]
        if method in ("retain", "risk"):
            buffer = order[:max(count, int(np.ceil(0.20*n)))]
            kept = [i for i in buffer if current[i] > 1e-8][:count]
            held = set(kept)
            selection = kept + [i for i in order if i not in held][:count-len(kept)]
        desired = np.zeros(n)
        desired[selection] = min(cap, free/count)

    def step(goal):
        delta = goal - current
        turnover = float(np.abs(delta).sum())
        scale = min(1., constraints["max_turnover"]/max(turnover, 1e-15))
        return np.maximum(0., current + scale*delta)

    def mapping(values):
        return dict(zip(symbols, map(float, values)))

    target = step(desired)
    if method == "risk" and "estimate_tracking_error" in constraints:
        # Compare feasible endpoints under identical gross exposure and turnover.
        # The segment joining them is feasible; keep as much of the alpha tilt as allowed.
        estimate = constraints["estimate_tracking_error"]
        limit = 0.90 * constraints["tracking_limit_pp"]
        if (estimate(mapping(target)) or 0.) > limit:
            base = step(np.full(n, min(cap, free/n)))
            if (estimate(mapping(base)) or 0.) >= limit:
                target = base
            else:
                low, high = 0., 1.
                for _ in range(12):
                    mid = (low+high)/2
                    if (estimate(mapping(base+mid*(target-base))) or 0.) <= limit:
                        low = mid
                    else:
                        high = mid
                target = base + low*(target-base)
    return mapping(target)

