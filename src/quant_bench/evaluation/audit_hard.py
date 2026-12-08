"""Point-in-time probes. Untrusted functions receive plain market data only."""
from ..contracts import CandidateError
from . import audit
from .audit_levels import allocation_ok
from .audit_scenarios import (decision, example, feature_inputs, probes, reference_signal,
                              validate_case)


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


def reproduces(task, invoke, case):
    if task.diagnosis_rules.truth == "leakage":
        stable, _ = time_check(invoke, case)
        return not stable
    return not allocation_ok(task, invoke, *decision(task, case))


def behavior(task, invoke, session):
    groups = {"logic": [], "leakage": [], "normal": []}
    for group, case in probes(task, session):
        validate_case(task, case)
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


def public_trial(task, root, image, deadline, predicted):
    if (root/"witness.json").exists():
        validate_case(task, audit.document(root/"witness.json"))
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
