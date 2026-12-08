"""Route frozen code to the same daily evaluators for trials, verification and replay."""
from itertools import combinations
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd

from ..contracts import CandidateError
from ..data.policy import FIELDS
from . import portfolio
from .baselines import equal_weight
from .factor import formula
from .library_metrics import compare
from .metrics import factor_metrics, member_values, open_to_open_returns
from .prediction import score_bundle
from .strategy import remaining, strategy_process


def required_files(task, component="full"):
    if task.diagnosis == "audit":
        return ("diagnosis.json",)
    if task.kind == "prediction" or (task.diagnosis and component == "prediction"):
        return ("predict.py",)
    if task.kind != "end_to_end":
        return ("strategy.py",)
    return {"factor": ("factors.json",),
            "prediction": ("factors.json", "model/predict.py"),
            "portfolio": ("portfolio/strategy.py",),
            "full": ("factors.json", "model/predict.py", "portfolio/strategy.py")}[component]


def private_factors(path, panel, bounds, output, deadline, *, horizon):
    try:
        doc = json.loads(path.read_text())
        entries = doc["factors"]
        if not isinstance(entries, list) or not entries:
            raise ValueError()
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise CandidateError("factors.json needs a non-empty factors list") from exc
    truth = open_to_open_returns(panel, bounds, horizon=horizon)
    results, features, daily = {}, {}, {}
    for entry in entries:
        remaining(deadline)
        if not isinstance(entry, dict) or not isinstance(entry.get("source"), str):
            raise CandidateError("each factor needs name and source")
        name = entry.get("name")
        if (not isinstance(name, str) or not name.strip() or name in features
                or name in ("date", "symbol", "y", *FIELDS)):
            raise CandidateError("invalid or duplicate factor name")
        wide = member_values(panel, formula(entry["source"], panel))
        features[name] = wide.rename_axis(columns="symbol").T.stack()
        daily[name] = wide.reindex_like(truth)
        results[name] = factor_metrics(daily[name], truth)
        if results[name]["eligibility"] != "eligible":
            raise CandidateError("factor does not meet rank coverage: " + name)
    comparisons = {}
    for a, b in combinations(features, 2):
        remaining(deadline)
        pair = compare(daily[a], daily[b], truth.notna(), truth, min_valid_days=1, measure_gain=False)
        comparisons[f"{a} / {b}"] = pair
    matrix = pd.DataFrame(features).reindex(panel.index)
    if output is not None:
        keep = matrix.index.get_level_values("date").isin(truth.index)
        if "in_universe" in panel:
            keep = keep & panel.in_universe.to_numpy()
        matrix.loc[keep].reset_index().to_parquet(output / "factors.parquet", index=False)
    return matrix, {"factors": results, "correlations": comparisons}


def check_legacy_equal_weight(task, image, root, panel, deadline, features):
    """Probe the published rebalancing specification on unseen accounts, away from P&L."""
    bounds = task.test
    dates = panel.close.unstack("symbol").loc[str(bounds[0]):str(bounds[1])].index
    membership = panel.in_universe.unstack("symbol") if task.dynamic_universe else None
    rules = task.portfolio.model_dump()
    passed = 0
    cases = [(0, 0.), (3, .09), (None, None), (7, .11), (2, .14)]
    with strategy_process(image, root, panel, deadline, task.strategy_step_seconds, features=features) as decide:
        for when, (held, value) in zip(dates, cases):
            symbols = (sorted(task.universe) if membership is None else
                       membership.columns[membership.loc[when]].tolist())
            if held is None:
                held, value = len(symbols), .8 / len(symbols)
            weights = {s: value if i < held else 0. for i, s in enumerate(symbols)}
            account = {"weights": weights, "cash": (1-sum(weights.values()))*rules["initial_cash"],
                       "nav": rules["initial_cash"], "fills": {}}
            if membership is not None:
                account["exit_weights"] = {}
            expected = equal_weight(when, account, rules, None)
            actual = decide(when, account, rules, None)
            passed += int(isinstance(actual, dict) and set(actual) <= set(weights) and
                          all(type(actual.get(k)) in (int, float) and
                              abs(actual[k] - v) <= 1e-7 for k, v in expected.items()))
    return passed / min(len(cases), len(dates))


def score_submission(task, session, root, image, stage, *, component="full", output=None, deadline=None):
    deadline = min(deadline or float("inf"), time.monotonic() + task.grading_seconds)
    if task.diagnosis == "audit":
        if getattr(task.diagnosis_rules, "difficulty", "easy") == "easy":
            from .audit import score_audit
        else:
            from .audit_levels import score_audit
        return score_audit(task, session, root, image, stage, deadline)
    if task.diagnosis == "fraction":
        from .fraction import score_fraction
        return score_fraction(task, session, root, image, stage, deadline, output)
    if task.kind == "prediction" or (task.diagnosis and component == "prediction"):
        return score_bundle(task, session, root, image, stage, task.grading_seconds, deadline=deadline, output=output)

    panel = session.history(stage)
    bounds = getattr(task, stage)
    diagnostics, predictions = {}, None
    monitor = None
    if task.allocation_rules:
        from .allocation import AllocationMonitor
        from .allocation_signals import fixed_signals
        predictions = fixed_signals(session, stage)
        monitor = AllocationMonitor(task, panel)
    if task.kind == "end_to_end":
        if component != "portfolio":
            private, diagnostics = private_factors(root / "factors.json", panel, bounds, output, deadline,
                                                   horizon=task.horizon)
            if component == "factor":
                return diagnostics
            features = panel[list(FIELDS)]
            if task.feature_library:
                features = features.join(session.prediction_features(stage).drop(columns=list(FIELDS), errors="ignore"))
            if set(private) & set(features):
                raise CandidateError("private factor name collides with a supplied feature")
            model, predictions = score_bundle(task, session, root/"model", image, stage, task.grading_seconds,
                                               deadline=deadline, features=features.join(private),
                                               output=output, return_signals=True)
            if not model["valid_days"]:
                raise CandidateError("model has no rankable predictions")
            diagnostics["model"] = model
            if component == "prediction":
                return diagnostics
        root = root/"portfolio"

    features = session.prediction_features(stage) if task.feature_library and task.kind == 'diagnosis' else None

    def backtest(bundle, dest=None):
        with strategy_process(image, bundle, panel, deadline, task.strategy_step_seconds, features=features,
                              allocation_start=bounds[0] if monitor else None) as decide:
            return portfolio.score(None, panel, bounds, task.portfolio, session.confirmed_open_halt,
                                   strategy=decide, signals=predictions, output=dest, monitor=monitor)

    result = backtest(root, output)
    if task.diagnosis == "repair" and stage == "test":
        result["repair_rate"] = check_legacy_equal_weight(task, image, root, panel, deadline, features)
    elif task.diagnosis == "improve":
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            base.chmod(0o755)
            (base/"strategy.py").write_text(task.baseline)
            (base/"strategy.py").chmod(0o444)
            reference = backtest(base)
        result["baseline_sr"] = reference["sr"]
        result["delta_sr"] = (result["sr"] - reference["sr"]
                              if result["sr"] is not None and reference["sr"] is not None else None)
    return {**result, **diagnostics}
