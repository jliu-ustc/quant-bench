"""Shared, operator-only grading for the second generation of blind audits."""
from statistics import mean

from ..contracts import CandidateError
from . import audit


def allocation_ok(task, invoke, signal, account, expected):
    actual = invoke(scores=signal, weights=account, constraints=task.portfolio.model_dump())
    weights = account["weights"] if task.diagnosis_rules.difficulty == "hard" else account
    if not audit.legal_weights(expected, weights, task.portfolio):
        raise RuntimeError("invalid reference allocation")
    return audit.legal_weights(actual, weights, task.portfolio) and all(
        audit.close(actual.get(s, 0.), expected[s]) for s in weights)


def rates(groups, truth):
    # Count scenarios, not days. Both faulty components and unaffected behavior
    # must be exercised. The control must pass every group.
    if set(groups) != {"logic", "leakage", "normal"} or not all(groups.values()):
        raise RuntimeError("empty diagnostic test group")
    focus = "leakage" if truth == "leakage" else "logic"
    regression = [v for kind, checks in groups.items() if kind != focus for v in checks]
    return mean(groups[focus]), mean(regression)


def score_audit(task, session, root, image, stage, deadline):
    if task.diagnosis_rules.difficulty == "medium":
        from . import audit_medium as suite
    else:
        from . import audit_hard as suite
    predicted = audit.verdict(root)
    if stage == "validation":
        return suite.public_trial(task, root, image, deadline, predicted)
    truth = task.diagnosis_rules.truth
    if truth == "clean":
        with audit.original(task, image, deadline) as original:
            if rates(suite.behavior(task, original, session), truth) != (1., 1.):
                raise RuntimeError("invalid clean baseline")
        return audit.results(truth, predicted)
    if predicted == "clean":
        return audit.results(truth, predicted)
    reproduced = False
    try:
        case = suite.validate_case(task, audit.document(root / "witness.json"))
    except CandidateError:
        pass  # An absent or illegal witness forfeits only W.
    else:
        with audit.original(task, image, deadline) as original:
            reproduced = suite.reproduces(task, original, case)
    try:
        with audit.worker(image, root, deadline, task.strategy_step_seconds) as invoke:
            fix, preserve = rates(suite.behavior(task, invoke, session), truth)
    except CandidateError:
        fix, preserve = 0., 0.
    return audit.results(truth, predicted, reproduced, fix, preserve)
