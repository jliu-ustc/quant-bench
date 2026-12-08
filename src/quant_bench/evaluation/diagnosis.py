"""Private rule identity and publication checks shared by the diagnosis evaluators."""
import hashlib
from pathlib import Path

from ..report import fingerprint


def _sources(task):
    here = Path(__file__).resolve().parent
    if task.diagnosis == "audit":
        paths = ["audit.py", "audit_reference.py", "../research/audit_worker.py"]
        level = getattr(task.diagnosis_rules, "difficulty", "easy")
        if level != "easy":
            paths += ["audit_levels.py", f"audit_{level}.py"]
        if level == "hard":
            paths += ["audit_scenarios.py", "metrics.py"]
    else:
        paths = ["fraction.py", "strategy.py", "../research/allocate.py", "../research/history.py", "metrics.py"]
    from .legacy_allocation_hashes import v1_source
    sources = {p: hashlib.sha256((here / p).read_bytes()).hexdigest() for p in paths + ["portfolio.py"]}
    sources["portfolio.py"] = v1_source("evaluation/portfolio.py", sources["portfolio.py"])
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


def replay_uses_legacy_driver(task, expected):
    """Recognize only exact published source transitions, never arbitrary digest mismatches."""
    sources = _sources(task)
    if _digest(task, sources) == expected:
        return False
    # Allocation v1 only adds opt-in observation and seed-history paths. Archived
    # diagnostic tasks never enable either. Accept only their exact source transitions.
    if sources["portfolio.py"] == "bab6697a72dd311301ffe88462416fbf664665b4e69afca97d92d5e7491dd6d4":
        sources["portfolio.py"] = "2a2176524c25a8bfbc12b32340a2118cd409f59d8ef8c4e282ae98de6eb0e9d6"
    if sources.get("strategy.py") == "6288ab66e3bc3aa329377cecff96127783e91ba54a0e0767ce57c6c51c1d66fc":
        sources["strategy.py"] = "defafeb6e7d292c93debbf7813bd8c2ccd990439c655600aff76b49974549304"
    if _digest(task, sources) == expected:
        return False
    fraction = task.diagnosis == "fraction"
    if fraction:
        # The new launcher can run the original, unmodified allocation script.
        if sources["strategy.py"] != "defafeb6e7d292c93debbf7813bd8c2ccd990439c655600aff76b49974549304":
            raise ValueError("diagnosis rules differ from frozen run")
        sources["strategy.py"] = "9c69efacd7d55000ab9707734285f01ec3676602a90140c46b1a336106a63f36"
        driver = Path(__file__).parents[1] / "research/_allocate_v1.py"
        sources["../research/allocate.py"] = hashlib.sha256(driver.read_bytes()).hexdigest()
        del sources["../research/history.py"]
        if _digest(task, sources) == expected:
            return True
    # The optional cadence parameter left daily execution unchanged. Audit and
    # fraction tasks always use this daily path, including historical records.
    if sources["portfolio.py"] == "2a2176524c25a8bfbc12b32340a2118cd409f59d8ef8c4e282ae98de6eb0e9d6":
        sources["portfolio.py"] = "f89b9608cb92be3244917477f2ef8cc674e6a12ef3e11d57da98a59e8f6e963f"
        if _digest(task, sources) == expected:
            return fraction
        # Before configurable forecast horizons, only open_to_open_returns differed.
        # The diagnostic backtest uses performance(), unchanged across these versions.
        if sources.get("metrics.py") == "fd075d71794ab18aaa55f309194046ac98b74bdf88ff7723fe5ddd1712373369":
            sources["metrics.py"] = "7fd4987a88c4a08bac4a1a4000c5050dca1bfc6b2667681d82a8505d5cfc974e"
            if _digest(task, sources) == expected:
                return fraction
    raise ValueError("diagnosis rules differ from frozen run")


def validate_fraction(task, store):
    from ..data.session import Session
    from .fraction import baseline
    session = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
    for stage, periods in (("validation", [task.validation]), ("test", task.diagnosis_rules.windows)):
        panel = session.history(stage)
        for bounds in periods:
            baseline(task, session, panel, bounds)
