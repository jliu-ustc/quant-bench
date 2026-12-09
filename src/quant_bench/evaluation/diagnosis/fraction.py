"""Paired open-to-open replay. Only a scalar ever crosses back from the agent."""
import math
from statistics import median

from ...contracts import CandidateError, DataUnavailable
from ..portfolio import backtest as portfolio
from ..portfolio.allocation import strategy_process, remaining


def interpolate(weights, goal, rules, alpha):
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1 or not math.isfinite(alpha):
        raise CandidateError("rebalance_fraction must return a finite scalar in [0, 1]")
    gap = sum(abs(goal[s] - w) for s, w in weights.items())
    step = alpha * min(1., rules["max_turnover"] / gap) if gap else 0.
    return {s: w + step * (goal[s] - w) for s, w in weights.items()}


def restricted(decide=None):
    def allocate(day, state, rules, signals):
        weights = state["weights"]
        target = min(1 / len(weights), rules["max_weight"])
        goal = dict.fromkeys(weights, target)
        alpha = 1. if decide is None else decide(day, state, rules, goal)
        return interpolate(weights, goal, rules, alpha)
    return allocate


def replay(task, session, panel, period, strategy, output=None):
    dates = panel.index.get_level_values("date").unique().sort_values()
    dates = dates[(dates >= str(period[0])) & (dates <= str(period[1]))]
    if len(dates) < 3:
        raise DataUnavailable("too few sessions in comparison window")
    return portfolio.score(strategy, panel, period, task.portfolio, session.confirmed_open_halt,
                            output=output)


def baseline(task, session, panel, period):
    result = replay(task, session, panel, period, restricted())
    if result["sr"] is None or not math.isfinite(result["sr"]):
        raise DataUnavailable("undefined reference Sharpe ratio")
    return result


def paired_metrics(pairs):
    deltas = [row["delta_sr"] for row in pairs]
    valid = all(v is not None and math.isfinite(v) for v in deltas)
    return {"median_delta_sr": median(deltas) if valid else None,
            "valid_windows": sum(v is not None and math.isfinite(v) for v in deltas),
            "win_rate": sum(v > 0 for v in deltas) / len(pairs) if valid else None,
            "windows": pairs}


def score_fraction(task, session, root, image, stage, deadline, output):
    panel = session.history(stage)
    windows = task.diagnosis_rules.windows if stage == "test" else (task.validation,)
    pairs = []
    for index, bounds in enumerate(windows):
        remaining(deadline)
        reference = baseline(task, session, panel, bounds)
        dest = output / f"window-{index + 1}" if output else None
        if dest:
            dest.mkdir(exist_ok=True)
        # Fresh interpreter, cash, positions and transaction ledger in each window.
        with strategy_process(image, root, panel, deadline, task.strategy_step_seconds,
                              fraction_only=True) as decide:
            result = replay(task, session, panel, bounds, restricted(decide), dest)
        delta = result["sr"] - reference["sr"] if result["sr"] is not None else None
        pairs.append({"period": [str(x) for x in bounds], "baseline": reference,
                      "candidate": result, "delta_sr": delta})
    if stage == "validation":
        return {**result, "baseline_sr": reference["sr"], "delta_sr": delta}
    return paired_metrics(pairs)
