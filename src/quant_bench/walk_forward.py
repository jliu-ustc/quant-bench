"""Quarterly independent research runs, with one equal vote per hidden quarter."""
from collections import defaultdict
from datetime import date, datetime, time, timedelta
import math
from statistics import fmean, pstdev

from .contracts import Task

FOLDS = (1, 2, 3)
POLICY = "wfo-24m-6m-3m-equal-v1"


def months(start, offset):
    year, month = divmod(start.month - 1 + offset, 12)
    return date(start.year + year, month + 1, 1)


def windows(start):
    if start.day != 1:
        raise ValueError("WFO requires a test start on the first day of a month")

    def period(a, b):
        return months(start, a), months(start, b) - timedelta(days=1)
    return dict(train=period(-30, -6), validation=period(-6, 0), test=period(0, 3))


def enabled(task):
    return (task.version == 2 and not task.diagnosis
            and not (task.mining_rules and task.difficulty == "hard")
            and not task.admission and not task.walk_forward_fold)


def expand(task, *, fixed=False):
    """Build validated independent contracts. Never mutate a loaded task or its library."""
    if fixed or not enabled(task):
        return [task]
    if task.test[0].day != 1:
        raise ValueError("WFO requires a test start on the first day of a month")
    result = []
    for number in FOLDS:
        cfg = task.model_dump()
        cfg.update(windows(months(task.test[0], 3 * (number - 1))),
                   id=f"{task.id}_wf{number}", walk_forward_fold=number,
                   python_call_timeout_seconds=task.python_call_timeout_seconds or 300)
        if task.research_cutoff:
            # An explicit earlier embargo must not be loosened.
            cfg["research_cutoff"] = min(task.research_cutoff,
                                         datetime.combine(cfg["train"][1], time.max, task.timezone))
        if task.mining_rules:
            cfg["mining_rules"]["windows"] = (cfg["test"],)
            path = task.factor_library_path
            if path and path.name == "mining-v1.json":
                cfg["factor_library_path"] = path.with_name("mining-wfo-v1.json")
        result.append(Task.model_validate(cfg))
    return result


def _versioned_forecast(row):
    evaluator = row.get("evaluator")
    if evaluator:
        return evaluator.startswith("prediction-transfer-")
    # Older exports omit the evaluator. Mining records include residual variance
    # and hash their per-quarter dates, whereas forecast rules span all quarters.
    metrics = row.get("metrics") or {}
    return "ridge_rank_ic" in metrics or (
        row.get("rules_sha256") is not None and "residual_variance_ratio" not in metrics
    )


def aggregate(rows, *, repeats=1):
    """Average the configured attempts within each quarter; require all three quarters."""
    groups = defaultdict(list)
    for row in rows:
        task_id = row.get("task_id") or ""
        base, sep, suffix = task_id.rpartition("_wf")
        if sep and base and suffix in ("1", "2", "3"):
            groups[base, row.get("harness"), row.get("model"), row.get("research_mode", "unrecorded")].append((int(suffix), row))
    output = []
    for (base, harness, model, mode), items in groups.items():
        metrics = {r.get("primary_metric") for _, r in items if r.get("primary_metric")}
        key = next(iter(metrics)) if len(metrics) == 1 else None
        values = []
        for number in FOLDS:
            matches = [r for fold, r in items if fold == number]
            scores = []
            for row in matches:
                metrics = row.get("metrics") or {}
                value = metrics.get(key)
                if (row.get("status") == "scored" and key and row.get("primary_metric") == key
                        and metrics.get("eligibility", "eligible") == "eligible"
                        and type(value) in (int, float) and math.isfinite(value)):
                    scores.append(value)
            values.append(fmean(scores) if len(scores) == len(matches) == repeats else None)
        same_data = len({r.get("snapshot_sha256") for _, r in items}) == 1
        rules = {r.get("rules_sha256") for _, r in items}
        same_rules = key != "portfolio_utility" or len(rules) == 1
        if key in ("incremental_ic", "robust_incremental_ic"):
            same_rules = len({r.get("evaluator") for _, r in items}) == 1
        if key == "rank_ic" and any(_versioned_forecast(r) for _, r in items):
            same_rules = len(rules) == 1 and all(isinstance(digest, str) and digest.strip() for digest in rules)
        score = fmean(values) if same_data and same_rules and None not in values else None
        # Retain the original hard rule. Applying a separate penalty per quarter
        # would omit between-quarter instability, even for identical submissions.
        if key == "robust_incremental_ic" and score is not None:
            scenes = [r["metrics"].get("scenes", []) for _, r in items]
            penalties = {r.get("wfo_penalty") for _, r in items}
            gains = [s.get("incremental_ic") for group in scenes for s in group]
            same_groups = len({frozenset(s.get("group") for s in group) for group in scenes}) == 1
            if (len(penalties) != 1 or None in penalties or not same_groups
                    or any(len(group) != 2 or len({s.get("group") for s in group}) != 2 for group in scenes)
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in gains)):
                score = None
            else:
                # Penalize differences across quarter/group scenarios after averaging attempts.
                by_scenario = defaultdict(list)
                for (fold, _), group in zip(items, scenes, strict=True):
                    for scene in group:
                        by_scenario[fold, scene["group"]].append(scene["incremental_ic"])
                scenario_means = [fmean(g) for g in by_scenario.values()]
                score = fmean(scenario_means) - penalties.pop() * pstdev(scenario_means)
        output.append(dict(task_id=base, harness=harness, model=model, research_mode=mode, policy=POLICY,
                           primary_metric=key, quarters=values, score=score,
                           status="scored" if score is not None else "no_valid_score"))
    return output
