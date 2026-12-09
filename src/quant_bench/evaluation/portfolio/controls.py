"""Deterministic portfolio controls. This source also runs unchanged as a CPU strategy bundle."""
import numpy as np


def allocate(method, as_of_date, history, portfolio, constraints, signals):
    symbols = sorted(portfolio["weights"])
    current = np.array([portfolio["weights"][s] for s in symbols])
    n = len(symbols)
    cap = constraints["max_weight"]
    free = max(0., 1. - sum(portfolio.get("exit_weights", {}).values()))
    if not n:
        return {}
    if method in ("rank", "retain", "risk", "timing"):
        if constraints.get("ranking"):
            signals = {s: -signals.get(s, n + 1) for s in symbols}
        elif signals is None:
            closes = history.groupby("symbol").close
            momentum = closes.last() / closes.first() - 1
            signals = {s: float(momentum.get(s, 0.)) for s in symbols}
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
        floor = constraints.get("minimum_weight", 0.)
        start = np.maximum(current, floor)
        delta = np.maximum(goal, floor) - start
        budget = max(0., constraints["max_turnover"] - np.abs(start-current).sum())
        scale = min(1., budget / max(np.abs(delta).sum(), 1e-15))
        return np.maximum(0., start + scale*delta)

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



def allocation_benchmark(state, constraints, rankings, ranking_rule, minimum):
    symbols = sorted(state["weights"])
    chosen = symbols if ranking_rule is None else sorted(rankings, key=lambda s: (rankings[s], s))[:ranking_rule.benchmark_count]
    if not chosen:
        return {}
    free = max(0., 1 - sum(state.get("exit_weights", {}).values()))
    weight = min(constraints["max_weight"], free / len(chosen))
    target = np.array([weight if s in chosen else 0. for s in symbols])
    current = np.array([state["weights"][s] for s in symbols])
    lower = np.maximum(current, minimum)
    available = max(0., constraints["max_turnover"] - np.abs(lower-current).sum())
    step = min(1., available / max(1e-15, np.abs(target-lower).sum()))
    return dict(zip(symbols, map(float, lower + step*(target-lower))))
