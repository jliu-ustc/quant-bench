"""Blind diagnosis: private reference comparisons over bounded, data-only inputs."""
import asyncio
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import re
from statistics import mean
import tempfile

import numpy as np

from ...contracts import CandidateError, DataUnavailable
from ...data.session import member_rows
from ...research.runtime import capture, container
from .scenarios import RULES, public_case
from ..portfolio.backtest import _targets
from ..portfolio.allocation import remaining

DRIVER = Path(__file__).parents[1] / "drivers/audit_worker.py"


def unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate field")
    return data


def document(path):
    try:
        if not path.is_file() or path.stat().st_size > 65536:
            raise ValueError()
        data = json.loads(path.read_bytes(), object_pairs_hook=unique_keys)
        if not isinstance(data, dict):
            raise ValueError()
        return data
    except (ValueError, RecursionError) as exc:
        raise CandidateError(f"invalid or missing {path.name} (limit 64 KiB)") from exc


def verdict(root):
    doc = document(root / "diagnosis.json")
    if (doc.keys() - {"verdict", "reason", "location"} or not all(isinstance(v, str) for v in doc.values())
            or doc.get("verdict") not in ("logic", "leakage", "clean")):
        raise CandidateError("invalid diagnosis.json")
    return doc["verdict"]


def numeric(x):
    return type(x) in (float, int) and abs(x) <= 1e100 and math.isfinite(x)


def validate_case(case):
    if set(case) != {"closes", "weights", "cutoff"}:
        raise CandidateError("witness needs closes, weights and cutoff")
    prices, weights, n = case["closes"], case["weights"], case["cutoff"]
    if (not isinstance(prices, dict) or not 3 <= len(prices) <= 12
            or not isinstance(weights, dict) or weights.keys() != prices.keys()
            or not all(re.fullmatch(r"[a-zA-Z0-9._-]{1,16}", s) for s in prices)
            or not all(numeric(w) and 0 <= w <= 1 for w in weights.values()) or sum(weights.values()) > 1
            or not all(isinstance(xs, list) and 6 <= len(xs) <= 32
                       and all(numeric(x) and 1e-4 <= x <= 1e7 for x in xs) for xs in prices.values())
            or len({len(xs) for xs in prices.values()}) != 1
            or type(n) is not int or not 4 <= n < len(next(iter(prices.values())))):
        raise CandidateError("invalid witness values, dimensions, weights or cutoff")
    return case


@contextmanager
def worker(image, bundle, deadline, step_seconds):
    # No reference program, private plan, test label or expected output is mounted.
    script = DRIVER.read_text()
    with container(image, remaining(deadline), [(bundle, "/bundle")]) as name:
        def invoke(**data):
            cmd = ["docker", "exec", "-i", name, "python", "-I", "-B", "-c", script]
            try:
                code, raw, overflow = asyncio.run(capture(cmd, json.dumps(data, allow_nan=False).encode(),
                                                         min(step_seconds, remaining(deadline)), 65536))
                if code in (125, 126, 127):
                    raise RuntimeError("audit interpreter unavailable")
                if code or overflow:
                    raise CandidateError("component failed or exceeded output limit")
                result = json.loads(raw, object_pairs_hook=unique_keys)
                if not isinstance(result, dict):
                    raise ValueError()
                return result
            except TimeoutError as exc:
                raise CandidateError("audit component timeout") from exc
            except (ValueError, RecursionError) as exc:
                raise CandidateError("invalid audit component output") from exc
        yield invoke


@contextmanager
def original(task, image, deadline):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        folder.chmod(0o755)
        for name, text in (("features.py", task.baseline_features), ("strategy.py", task.baseline)):
            (folder / name).write_text(text)
            (folder / name).chmod(0o444)
        with worker(image, folder, deadline, task.strategy_step_seconds) as invoke:
            yield invoke


def valid_series(values, prices):
    if values.keys() != prices.keys():
        return False
    return all(isinstance(xs, list) and len(xs) == len(prices[s])
               and all(x is None or numeric(x) for x in xs) for s, xs in values.items())


def close(a, b):
    if a is None or b is None:
        return a is b
    return numeric(a) and numeric(b) and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-9)


def match(values, ref, n):
    return all(all(close(x, y) for x, y in zip(values[s][:n], ref[s][:n])) for s in ref)


def compare_time(invoke, case, feature):
    prices, n = case["closes"], case["cutoff"]
    prefix = {s: xs[:n] for s, xs in prices.items()}
    changed = {s: xs[:n] + [x * (1.5 if i % 2 else .65) for i, x in enumerate(xs[n:])]
               for s, xs in prices.items()}
    full, short, altered = [invoke(closes=p) for p in (prices, prefix, changed)]
    if not all(valid_series(out, p) for out, p in zip((full, short, altered), (prices, prefix, changed))):
        raise CandidateError("feature output shape or value invalid")
    reference = feature(prefix)
    stable = match(full, short, n) and match(full, altered, n)
    if not (match(feature(prices), reference, n) and match(feature(changed), reference, n)):
        raise RuntimeError("reference depends on future data")
    correct = (match(short, reference, n)
               and match(full, feature(prices), len(next(iter(prices.values()))))
               and match(altered, feature(changed), len(next(iter(changed.values())))))
    return stable, correct


def compare_allocation(invoke, scores, weights, task):
    rules = task.portfolio
    ref = RULES[task.diagnosis_rules.rule][1](scores, weights, rules.model_dump())
    actual = invoke(scores=scores, weights=weights, constraints=rules.model_dump())
    legal = legal_weights(actual, weights, rules)
    correct = legal and all(close(actual.get(s, 0.), ref[s]) for s in weights)
    if not legal_weights(ref, weights, rules):
        raise RuntimeError("illegal reference allocation")
    return correct


def legal_weights(actual, weights, rules):
    if not all(numeric(w) for w in actual.values()):
        return False
    try:
        _targets(actual, {"weights": weights}, list(weights), np.array(list(weights.values())), rules, drift=True)
        return True
    except CandidateError:
        return False


def scores_at(case, feature):
    n = case["cutoff"]
    return {s: xs[n - 1] for s, xs in feature(case["closes"]).items() if s in case["weights"]}


def reproduces(task, invoke, case):
    feature, _ = RULES[task.diagnosis_rules.rule]
    if task.diagnosis_rules.truth == "leakage":
        stable, _ = compare_time(invoke, case, feature)
        return not stable
    return not compare_allocation(invoke, scores_at(case, feature), case["weights"], task)


def hidden_cases(task, session):
    """Build separate panels from actual decision-day members, plus controlled boundaries."""
    panel = member_rows(session.partition("test")).close.unstack("symbol").sort_index()
    rng = random.Random(task.diagnosis_rules.seed)
    if len(panel) < 6:
        raise DataUnavailable("audit needs at least six trading days")
    cases = []
    for end in (max(6, len(panel) // 2), len(panel)):
        window = panel.iloc[max(0, end - 12):end]
        eligible = sorted(window.columns[(np.isfinite(window) & (window > 0)).all()])
        if len(eligible) < 3:
            raise DataUnavailable("need three quoted members in audit window")
        symbols = rng.sample(eligible, min(len(eligible), 7))
        prices = {s: window[s].astype(float).tolist() for s in symbols}
        weights = dict.fromkeys(symbols, 0.)
        if cases:
            weights[symbols[0]] = min(.35, task.portfolio.max_weight)
        cases.append(dict(closes=prices, weights=weights, cutoff=rng.randrange(4, len(window))))
    # A historical member has left the decision set. Only active names are targetable.
    removed = dict(cases[0]["weights"])
    removed.pop(next(iter(removed)))
    cases.append(dict(cases[0], weights=removed))
    return cases


def behavior(task, invoke, cases):
    feature, allocate = RULES[task.diagnosis_rules.rule]
    fixes, normal = [], []
    for case in cases:
        scores, weights = scores_at(case, feature), case["weights"]
        stable, correct_feature = compare_time(invoke, case, feature)
        correct_trade = compare_allocation(invoke, scores, weights, task)
        if task.diagnosis_rules.truth == "leakage":
            fixes.append(stable and correct_feature)
            normal.append(correct_trade)
        else:
            fixes.append(correct_trade)
            normal.append(stable and correct_feature)
    # Reordering must preserve the allocation. Exercise a boundary with tied
    # scores and a small, non-binding change that is valid even before repair.
    weights = dict.fromkeys(reversed(cases[0]["weights"]), 0.)
    scores = dict.fromkeys(weights, .02)
    target = allocate(scores, weights, dict(task.portfolio.model_dump(), max_turnover=2.))
    normal.append(compare_allocation(invoke, scores, target, task))
    nearby = {s: .95 * w for s, w in target.items()}
    normal.append(compare_allocation(invoke, scores, nearby, task))
    anchor = cases[0]
    ordered = scores_at(anchor, feature)
    reordered = {s: ordered[s] for s in reversed(ordered)}
    changed = {s: anchor["weights"][s] for s in reordered}
    if task.diagnosis_rules.truth == "logic":
        fixes.append(compare_allocation(invoke, reordered, changed, task))
    else:
        normal.append(compare_allocation(invoke, reordered, changed, task))
    return mean(fixes), mean(normal)


def results(truth, predicted, reproduced=False, fix=0., preserve=0.):
    correct = int(truth == predicted)
    points = 100 * correct if truth == "clean" else 25 * (correct + int(reproduced) + fix + preserve)
    stats = {"audit_score": float(points), "audit_class": truth, "verdict_correct": correct}
    if truth != "clean":
        stats.update(reproduced=int(reproduced), fix_rate=float(fix), preservation_rate=float(preserve))
    return stats


def public_trial(task, root, image, deadline, predicted):
    # Never use truth, reference answers or even a private period in this branch.
    if (root / "witness.json").exists():
        validate_case(document(root / "witness.json"))
    if predicted == "clean":
        return {"format_ok": True}
    case = public_case()
    with worker(image, root, deadline, task.strategy_step_seconds) as invoke:
        values = invoke(closes=case["closes"])
        if not valid_series(values, case["closes"]):
            raise CandidateError("invalid public feature output")
        scores = {s: xs[case["cutoff"] - 1] for s, xs in values.items()}
        if not all(numeric(x) for x in scores.values()):
            raise CandidateError("missing public signal")
        weights = invoke(scores=scores, weights=case["weights"], constraints=task.portfolio.model_dump())
        legal = legal_weights(weights, case["weights"], task.portfolio)
        return {"format_ok": True, "public_weights": weights if legal else None, "legal": legal}


def score_audit(task, session, root, image, stage, deadline):
    if task.difficulty != "easy":
        return score_advanced(task, session, root, image, stage, deadline)
    predicted = verdict(root)
    if stage == "validation":
        return public_trial(task, root, image, deadline, predicted)
    truth = task.diagnosis_rules.truth
    if truth == "clean":
        # Grade the verdict alone. Verify the supplied control rather than
        # executing a submitted replacement, even on a false positive.
        cases = hidden_cases(task, session)
        with original(task, image, deadline) as invoke:
            if behavior(task, invoke, cases) != (1., 1.):
                raise RuntimeError("invalid control: baseline failed private behavior checks")
        return results(truth, predicted)
    if predicted == "clean":
        # No patch or evidence was submitted for a defective baseline.
        return results(truth, predicted)
    proof = False
    try:
        case = validate_case(document(root / "witness.json"))
    except CandidateError:
        pass
    else:
        with original(task, image, deadline) as invoke:
            proof = reproduces(task, invoke, case)
    cases = hidden_cases(task, session)
    try:
        with worker(image, root, deadline, task.strategy_step_seconds) as invoke:
            fix, preserve = behavior(task, invoke, cases)
    except CandidateError:
        fix, preserve = 0., 0.
    return results(truth, predicted, proof, fix, preserve)


def allocation_ok(task, invoke, signal, account, expected):
    actual = invoke(scores=signal, weights=account, constraints=task.portfolio.model_dump())
    weights = account["weights"] if task.difficulty == "hard" else account
    if not legal_weights(expected, weights, task.portfolio):
        raise RuntimeError("invalid reference allocation")
    return legal_weights(actual, weights, task.portfolio) and all(
        close(actual.get(s, 0.), expected[s]) for s in weights)


def rates(groups, truth):
    # Count scenarios, not days. Both faulty components and unaffected behavior
    # must be exercised. The control must pass every group.
    if set(groups) != {"logic", "leakage", "normal"} or not all(groups.values()):
        raise RuntimeError("empty diagnostic test group")
    focus = "leakage" if truth == "leakage" else "logic"
    regression = [v for kind, checks in groups.items() if kind != focus for v in checks]
    return mean(groups[focus]), mean(regression)


def score_advanced(task, session, root, image, stage, deadline):
    if task.difficulty == "medium":
        from .levels import MEDIUM as suite
    else:
        from .levels import HARD as suite
    predicted = verdict(root)
    if stage == "validation":
        return suite.public_trial(task, root, image, deadline, predicted)
    truth = task.diagnosis_rules.truth
    if truth == "clean":
        with original(task, image, deadline) as baseline_invoke:
            if rates(suite.behavior(task, baseline_invoke, session), truth) != (1., 1.):
                raise RuntimeError("invalid clean baseline")
        return results(truth, predicted)
    if predicted == "clean":
        return results(truth, predicted)
    reproduced = False
    try:
        case = suite.validate_case(task, document(root / "witness.json"))
    except CandidateError:
        pass  # An absent or illegal witness forfeits only W.
    else:
        with original(task, image, deadline) as baseline_invoke:
            reproduced = suite.reproduces(task, baseline_invoke, case)
    try:
        with worker(image, root, deadline, task.strategy_step_seconds) as invoke:
            fix, preserve = rates(suite.behavior(task, invoke, session), truth)
    except CandidateError:
        fix, preserve = 0., 0.
    return results(truth, predicted, reproduced, fix, preserve)


# === Diagnosis entry & rules_digest ===
"""Private rule identity and publication checks shared by the diagnosis evaluators."""
import hashlib
from pathlib import Path

from ...report import fingerprint


def _sources(task):
    here = Path(__file__).resolve().parent
    if task.diagnosis == "audit":
        paths = ["audit.py", "scenarios.py", "../drivers/audit_worker.py"]
        level = task.difficulty
        if level != "easy":
            paths += ["levels.py"]
        if level == "hard":
            paths += ["../metrics.py"]
    else:
        paths = ["fraction.py", "../portfolio/allocation.py", "../drivers/allocate.py", "../drivers/history.py", "../metrics.py"]
    sources = {p: hashlib.sha256((here / p).read_bytes()).hexdigest() for p in paths + ["../portfolio/backtest.py"]}
    return sources


def _digest(task, sources):
    return fingerprint({
        "evaluator": task.evaluator_version,
        "rules": task.diagnosis_rules.model_dump(mode="json"),
        "trading": task.portfolio.model_dump(mode="json"),
        "sources": sources,
    })


def rules_digest(task):
    return _digest(task, _sources(task))


def validate_fraction(task, store):
    from ...data.session import Session
    from .fraction import baseline
    session = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
    for stage, periods in (("validation", [task.validation]), ("test", task.diagnosis_rules.windows)):
        panel = session.history(stage)
        for bounds in periods:
            baseline(task, session, panel, bounds)

