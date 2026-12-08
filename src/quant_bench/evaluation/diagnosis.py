"""Private rule identity and publication checks shared by the diagnosis evaluators."""
import hashlib
from pathlib import Path

from ..report import fingerprint


def _sources(task):
    here = Path(__file__).resolve().parent
    if task.diagnosis == "audit":
        paths = ["audit.py", "audit_reference.py", "../evaluation/drivers/audit_worker.py"]
        level = getattr(task.diagnosis_rules, "difficulty", "easy")
        if level != "easy":
            paths += [f"audit_{level}.py"]
        if level == "hard":
            paths += ["audit_scenarios.py", "metrics.py"]
    else:
        paths = ["fraction.py", "strategy.py", "../evaluation/drivers/allocate.py", "../evaluation/drivers/history.py", "metrics.py"]
    sources = {p: hashlib.sha256((here / p).read_bytes()).hexdigest() for p in paths + ["portfolio.py"]}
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
    from ..data.session import Session
    from .fraction import baseline
    session = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
    for stage, periods in (("validation", [task.validation]), ("test", task.diagnosis_rules.windows)):
        panel = session.history(stage)
        for bounds in periods:
            baseline(task, session, panel, bounds)
