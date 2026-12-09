"""Conditional edge cases for the single-decision blind audit contract."""
import random
from math import floor

from . import audit, scenarios as audit_reference
from .audit import allocation_ok


def winsor(closes):
    raw = audit_reference.momentum(closes)
    result = {}
    for s, xs in raw.items():
        out = [None] * 3
        for i in range(3, len(xs)):
            sample = sorted(xs[3:i+1])
            p = .9 * (len(sample) - 1)
            lo = floor(p)
            cap = sample[lo] + (p - lo) * (sample[min(lo+1, len(sample)-1)] - sample[lo])
            out.append(min(cap, xs[i]))
        result[s] = out
    return result


def rule(task):
    if task.diagnosis_rules.rule == "winsor-v1":
        return winsor, audit_reference.ranked
    return audit_reference.volatility, audit_reference.inverse_risk


def medium_validate_case(task, case):
    return audit.validate_case(case)


public_trial = audit.public_trial


def medium_reproduces(task, invoke, case):
    feature, allocate = rule(task)
    if task.diagnosis_rules.truth == "leakage":
        stable, _ = audit.compare_time(invoke, case, feature)
        return not stable
    scores = audit.scores_at(case, feature)
    weights = case["weights"]
    ref = allocate(scores, weights, task.portfolio.model_dump())
    return not allocation_ok(task, invoke, scores, weights, ref)


def medium_behavior(task, invoke, session):
    feature, allocate = rule(task)
    groups = {"logic": [], "leakage": [], "normal": []}
    rng = random.Random(task.diagnosis_rules.seed)
    cases = audit.hidden_cases(task, session)
    names = list(cases[0]["weights"])
    rules = task.portfolio.model_dump()

    def trade(group, scores, weights):
        goal = allocate(scores, weights, rules)
        groups[group].append(allocation_ok(task, invoke, scores, weights, goal))

    def features(group, prices, n):
        groups[group].append(all(audit.compare_time(invoke, {"closes": prices, "cutoff": n}, feature)))

    for case in cases:
        scores = audit.scores_at(case, feature)
        trade("logic", scores, case["weights"])
    # Real quotes check the full formula on unseen index members. Controlled
    # paths below force the event even when that quarter has no flat tapes.
    for case in cases[:2]:
        features("leakage", case["closes"], case["cutoff"])
    for i in range(3):
        rng.shuffle(names)
        symbols = names[:min(len(names), 3+i)]
        a, b, c = symbols[:3]
        if task.market == "cn":
            scores = dict.fromkeys(symbols, -.02)
            scores[b], scores[c] = .1, .09
            w = dict.fromkeys(reversed(symbols), 0.)
            w[a], w[b] = .4 - i*.06, .4
            trade("logic", scores, w)
            trade("normal", scores, dict.fromkeys(symbols, 0.))
            path = [10., 10., 10., 10., 12+i, 30+i, 22., 20.]
            n = 5
        else:
            scores = dict.fromkeys(symbols, .04)
            scores[a], scores[b] = .006 + .001*i, .025
            w = dict.fromkeys(reversed(symbols), 0.)
            # Starting at the capped portfolio exposes reinvestment even with
            # a binding turnover constraint for initial deployment.
            w = allocate(scores, w, dict(rules, max_turnover=2.))
            trade("logic", scores, w)
            trade("normal", dict.fromkeys(symbols, .02), dict.fromkeys(symbols, 0.))
            path = [9.+i] + [10.+i]*4 + [11.+i, 10.+i, 12.+i]
            n = 5
        prices = {s: [10.+rng.random() for _ in path] for s in symbols}
        prices[a] = path
        features("leakage", prices, n)
    flat = {s: [12.] * 7 for s in names}
    observed = invoke(closes=flat)
    groups["normal"].append(audit.valid_series(observed, flat) and audit.match(observed, feature(flat), 7))
    return groups


# === Hard PIT probes ===
"""Point-in-time probes. Untrusted functions receive plain market data only."""
from ...contracts import CandidateError
from . import audit
from .audit import allocation_ok
from .scenarios import (decision, example, feature_inputs, probes, reference_signal,
                              validate_case as hard_validate_case)


def valid_signal(actual, expected):
    return actual.keys() == expected.keys() and all(audit.numeric(v) for v in actual.values())


def equal(actual, expected):
    return valid_signal(actual, expected) and all(audit.close(actual[s], v) for s,v in expected.items())


def time_check(invoke, case):
    inputs = feature_inputs(case, case["cutoff"])
    reference = reference_signal(inputs[1])
    if not all(equal(reference_signal(x), reference) for x in inputs):
        raise RuntimeError("inconsistent point-in-time reference")
    values = [invoke(closes=x) for x in inputs]
    if not all(valid_signal(v, reference) for v in values):
        raise CandidateError("invalid feature response")
    stable = all(equal(v, values[0]) for v in values[1:])
    return stable, stable and all(equal(v, reference) for v in values)


def hard_reproduces(task, invoke, case):
    if task.diagnosis_rules.truth == "leakage":
        stable, _ = time_check(invoke, case)
        return not stable
    return not allocation_ok(task, invoke, *decision(task, case))


def hard_behavior(task, invoke, session):
    groups = {"logic": [], "leakage": [], "normal": []}
    for group, case in probes(task, session):
        hard_validate_case(task, case)
        if group == "leakage":
            groups[group].append(time_check(invoke, case)[1])
        else:
            signal, state, target = decision(task, case)
            good = allocation_ok(task, invoke, signal, state, target)
            if group == "normal":
                prefix = feature_inputs(case, case["cutoff"])[1]
                good = equal(invoke(closes=prefix), signal) and good
            groups[group].append(good)
    return groups


def hard_public_trial(task, root, image, deadline, predicted):
    if (root/"witness.json").exists():
        hard_validate_case(task, audit.document(root/"witness.json"))
    if predicted == "clean":
        return {"format_ok": True}
    case = example(task.market)
    with audit.worker(image, root, deadline, task.strategy_step_seconds) as invoke:
        signal, state, _ = decision(task, case)
        actual = invoke(closes=feature_inputs(case, case["cutoff"])[0])
        if not valid_signal(actual, signal):
            raise CandidateError("invalid public signal keys or values")
        result = invoke(scores=actual, weights=state, constraints=task.portfolio.model_dump())
        legal = audit.legal_weights(result, state["weights"], task.portfolio)
        return {"format_ok": True, "public_weights": result if legal else None, "legal": legal}


from types import SimpleNamespace as _NS
MEDIUM = _NS(reproduces=medium_reproduces, behavior=medium_behavior, public_trial=audit.public_trial, validate_case=medium_validate_case, winsor=winsor, rule=rule)
HARD = _NS(reproduces=hard_reproduces, behavior=hard_behavior, public_trial=hard_public_trial, validate_case=hard_validate_case, valid_signal=valid_signal, equal=equal, time_check=time_check)
