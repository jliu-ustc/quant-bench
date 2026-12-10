"""Summarize all started Harbor trials, including failures without a verifier reward."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from statistics import mean
from pathlib import Path


def duration(a, b):
    if a and b:
        start = datetime.fromisoformat(a.replace("Z", "+00:00"))
        end = datetime.fromisoformat(b.replace("Z", "+00:00"))
        return (end - start).total_seconds()


def audit_summary(rows):
    groups = {name: [] for name in ("logic", "leakage", "clean")}
    for row in rows:
        metrics = row.get("metrics") or {}
        name = metrics.get("audit_class")
        if row.get("status") == "scored" and name in groups:
            groups[name].append(metrics["audit_score"])
    scores = {name: mean(values) if values else None for name, values in groups.items()}
    clean = groups["clean"]
    return {"counts": {k: len(v) for k, v in groups.items()}, "class_means": scores,
            "macro_score": mean(scores.values()) if all(groups.values()) else None,
            "false_positive_rate": mean(v == 0 for v in clean) if clean else None}


def audit_levels(rows):
    """Group by the frozen rule, including failures in coverage only."""
    levels = {}
    for level in ("easy", "medium", "hard"):
        group = [row for row in rows if row.get("difficulty") == level]
        if not group:
            continue
        scored = [r["metrics"] for r in group if r.get("status") == "scored"
                  and (r.get("metrics") or {}).get("audit_class")]
        defects = [m for m in scored if m["audit_class"] != "clean"]
        levels[level] = dict(
            audit_summary(group), started=len(group), scored=len(scored),
            perfect=sum(m["audit_score"] == 100 for m in scored),
            accuracy=mean(m["verdict_correct"] for m in scored) if scored else None,
            defect_score=mean(m["audit_score"] for m in defects) if defects else None,
            components={key: mean(m[key] for m in defects) if defects else None
                        for key in ("verdict_correct", "reproduced", "fix_rate", "preservation_rate")},
        )
    return levels


def audit_by_method(rows):
    groups = defaultdict(list)
    for row in rows:
        if not (row.get("difficulty") or row.get("primary_metric") == "audit_score"
                or (row.get("metrics") or {}).get("audit_class")):
            continue
        key = (row["harness"], row["model"], json.dumps(row["research_budget"], sort_keys=True),
               json.dumps(row["budget_override"], sort_keys=True))
        groups[key].append(row)

    reports = []
    for (harness, model, budget, overrides), trials in groups.items():
        stats = audit_summary(trials)
        reports.append(dict(harness=harness, model=model, research_budget=json.loads(budget),
                            budget_override=json.loads(overrides), **stats, started=len(trials),
                            scored=sum(stats["counts"].values()), levels=audit_levels(trials)))
    return reports


def summarize(job, *, repeats=None):
    from ..walk_forward import aggregate
    manifest = job.parent / "experiment.json"
    experiment = json.loads(manifest.read_text()) if manifest.is_file() else {}
    group = experiment.get("groups", {}).get(job.name, {})
    mode = experiment.get("research", {}).get("mode", "unrecorded")
    frozen_tasks = {}
    rows = []
    for directory in sorted(p.parent for p in job.glob("*/config.json")):

        def read(rel, directory=directory):
            path = directory / rel
            return json.loads(path.read_text()) if path.is_file() else {}

        config = read("config.json")
        agent = config.get("agent") or {}
        trial = read("result.json")
        bench = read("verifier/result.json")
        details = bench.get("execution") or read("quantbench/execution.json")
        error = trial.get("exception_info") or {}
        exception_type = error.get("exception_type")
        failure_stage = bench.get("failure_stage")
        if exception_type == "AgentTimeoutError" and bench.get("status") != "scored":
            status = "timeout"
            failure_stage = "research"
        elif bench.get("status"):
            status = bench["status"]
        elif exception_type or trial.get("finished_at"):
            status = "infrastructure_failure"
            failure_stage = exception_type or "orchestration"
        else:
            status = "running"
        phases = {}
        for field in (
            "environment_setup",
            "agent_setup",
            "agent_execution",
            "verifier",
        ):
            phase = trial.get(field) or {}
            phases[field] = duration(phase.get("started_at"), phase.get("finished_at"))
        task_id = bench.get("task_id") or Path((config.get("task") or {}).get("path") or "").name or None
        level = bench.get("difficulty")
        overrides = bench.get("budget_override", group.get("budget", {}))
        budget = bench.get("research_budget")
        # A timed-out trial may have no verifier receipt. Its public frozen task still identifies the audit.
        if budget is None and task_id in experiment.get("tasks", {}):
            import yaml
            from .matrix import BUDGET_FIELDS
            if task_id not in frozen_tasks:
                path = manifest.parent / "tasks" / task_id / "task.yaml"
                try:
                    config_data = yaml.safe_load(path.read_text())
                except (OSError, yaml.YAMLError):
                    config_data = None
                frozen_tasks[task_id] = config_data if isinstance(config_data, dict) else {}
            task = frozen_tasks[task_id]
            if task.get("kind") == "diagnosis":
                level = level or task.get("difficulty")
                budget = {**{k: task[k] for k in BUDGET_FIELDS if k in task}, **overrides}
        rows.append(
            {
                **({"difficulty": level} if level else {}),
                "trial": directory.name,
                "status": status,
                "failure_stage": failure_stage,
                "harbor_exception": exception_type,
                "task_id": task_id,
                "research_budget": budget,
                "budget_override": overrides,
                "research_mode": bench.get("research_mode", mode),
                "snapshot_sha256": bench.get("snapshot_sha256"),
                "evaluator": bench.get("evaluator"),
                "rules_sha256": bench.get("rules_sha256"),
                "wfo_penalty": bench.get("wfo_penalty"),
                "primary_metric": bench.get("primary_metric"),
                "harness": details.get("harness") or bench.get("harness") or (agent.get("kwargs") or {}).get("profile"),
                "model": details.get("model") or bench.get("model") or agent.get("model_name"),
                "metrics": bench.get("metrics"),
                "usage": details.get("usage"),
                "usage_source": details.get("usage_source"),
                "tool_counts": details.get("tool_counts"),
                "end_to_end_seconds": duration(
                    trial.get("started_at"), trial.get("finished_at")
                ),
                "harbor_phases_seconds": phases,
                "error": bench.get("error") or error.get("exception_message"),
                "prepare_seconds": details.get("prepare_seconds"),
                "agent_seconds": details.get("agent_seconds"),
                "grading_seconds": details.get("verification_seconds"),
            }
        )
    counts = Counter(r["status"] for r in rows)
    audits = audit_by_method(rows)
    if repeats is None:
        repeats = group.get("repeats", 1)
    wfo = aggregate(rows, repeats=repeats)
    return {
        "research_mode": mode,
        **({"walk_forward": wfo} if wfo else {}),
        **({"audit_by_method": audits} if audits else {}),
        # Preserve the single-combination report format without ever publishing mixed metrics.
        **({"audit_levels": audits[0]["levels"], "audit": audit_summary(rows)} if len(audits) == 1 else {}),
        "started": len(rows),
        "scored": counts["scored"],
        "success_rate": counts["scored"] / len(rows) if rows else None,
        "statuses": dict(counts),
        "trials": rows,
    }


def print_job_scores(job, stream):
    from ..progress import print_score_table

    summary = summarize(job)
    print(
        f"QuantBench · {job.name} · 检索 {summary['research_mode']} · 已评分 {summary['scored']}/{summary['started']} 场",
        file=stream,
    )
    for item in summary.get("walk_forward", []):
        print(f"WFO · {item['task_id']} · {item['harness']} · {item['model']} · {item['primary_metric']} "
              f"· {item['quarters']} · 汇总分 {item['score']}", file=stream)
    for audit in summary.get("audit_by_method", []):
        budget = audit["research_budget"] or audit["budget_override"]
        kind = "自定义" if audit["budget_override"] else "标准"
        print(f"盲诊 · {audit['model']} · {audit['harness']} · {kind}预算 {budget} · "
              f"有效 {audit['scored']}/{audit['started']} · 分组均分 {audit['class_means']} · 宏平均 {audit['macro_score']} · "
              f"正常题误报率 {audit['false_positive_rate']}", file=stream)
    for row in summary["trials"]:
        directory = job / row["trial"]
        output = directory / "verifier/result.json"
        result = json.loads(output.read_text()) if output.is_file() else {}
        config = json.loads((directory / "config.json").read_text())
        agent = config.get("agent") or {}
        execution = result.get("execution") or {}
        info = [("场次", directory.name), ("状态", row["status"])]
        for label, value in (
            ("智能体", result.get("harness") or execution.get("harness")),
            ("模型", execution.get("model") or agent.get("model_name")),
        ):
            if value:
                info.append((label, value))
        if row["end_to_end_seconds"] is not None:
            label = "端到端耗时"
            info.append((label, f"{row['end_to_end_seconds']:.2f} 秒"))
        if row["usage"] is not None:
            info.append(("本次 token", f"{row['usage']:,}"))
        if row["error"]:
            info.append(("错误", row["error"]))
        print_score_table(result, stream, run_info=info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(summarize(parser.parse_args().job), ensure_ascii=False, indent=2))


def refresh(experiment):
    """Recompute from authoritative trial results; retries replace their original row."""
    from statistics import stdev
    import fcntl
    from . import load_json, store_json
    with (experiment / ".summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = load_json(experiment / "experiment.json")
        mode = config.get("research", {}).get("mode", "unrecorded")
        rows = []
        grouped = {}
        by_group = {}
        for name, group in config["groups"].items():
            job = experiment / name
            report = summarize(job, repeats=group.get("repeats", 1))
            by_group[name] = {k: v for k, v in report.items() if k != "trials"}
            for row in report["trials"]:
                row["group"] = name
                row["budget"] = group["budget"]
                rows.append(row)
                key = (row["task_id"], row["harness"], row["model"], json.dumps(group["budget"], sort_keys=True))
                grouped.setdefault(key, []).append(row)
        aggregate_rows = []
        for (task, method, model, budget), trials in grouped.items():
            values = [r["metrics"][r["primary_metric"]] for r in trials if r["status"]=="scored"]
            item=dict(task=task, method=method, model=model, research_mode=mode, budget_override=json.loads(budget),
                      valid=len(values), total=len(trials), mean=mean(values) if values else None)
            if len(values)>1:
                item["std"]=stdev(values)
            aggregate_rows.append(item)
        audits = audit_by_method(rows)
        store_json(experiment / "summary.json", {"research_mode":mode, "trials":rows, "scores":aggregate_rows,
                                                "groups":by_group, **({"audit_by_method": audits} if audits else {})})


def update_native_result(trial):
    """Update a completed single-step local Harbor trial after a standalone retry."""
    from collections import defaultdict
    import fcntl
    from harbor.utils.pass_at_k import compute_pass_at_k_by_evals
    from harbor.metrics.mean import Mean
    from harbor.models.job.result import JobStats
    from harbor.models.trial.result import ExceptionInfo, TrialResult
    from . import load_json, store_json

    job = trial.parent
    completed = trial / "result.json"
    if not completed.is_file():
        return
    with (job / ".native-summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = load_json(completed)
        if not data.get("finished_at"):
            return
        official = load_json(trial / "verifier/result.json")
        error = data.get("exception_info") or {}
        grading_error = ("grading failed; see" in error.get("exception_message", "")
                         or error.get("exception_type") == "VerifierTimeoutError")
        if official["status"] == "infrastructure_failure":
            data["verifier_result"] = None
            if not error or grading_error:
                failure = RuntimeError(f"grading failed; see {trial / 'verifier/result.json'}: {official.get('error', '')}")
                data["exception_info"] = ExceptionInfo.from_exception(failure).model_dump(mode="json")
        else:
            data["verifier_result"] = {"rewards": load_json(trial / "verifier/reward.json")}
            if grading_error:
                data["exception_info"] = None
        parsed = TrialResult.model_validate(data)
        data["reward_valid"] = parsed.reward_valid
        store_json(completed, data)

        job_path = job / "result.json"
        if not job_path.is_file():
            return
        report = load_json(job_path)
        trials = [TrialResult.model_validate(load_json(p)) for p in sorted(job.glob("*/result.json"))]
        old = report["stats"]
        stats = JobStats.from_trial_results(trials, n_total_trials=old.get("n_total_trials",len(trials)),
                                            n_retries=old.get("n_retries",0))
        rewards = defaultdict(list)
        for t in trials:
            if t.reward_valid and t.verifier_result is not None:
                agent = t.agent_info
                key = JobStats.format_agent_evals_key(agent.name, agent.model_info.name if agent.model_info else None,
                                                     t.source or "adhoc")
                rewards[key].append(t.verifier_result.rewards)
        for key, values in rewards.items():
            stats.evals[key].metrics.append(Mean().compute(values))
        for key, values in compute_pass_at_k_by_evals(trials).items():
            stats.evals[key].pass_at_k = values
        report["stats"] = stats.model_dump(mode="json")
        store_json(job_path, report)


def refresh_completed_trial(trial):
    """Use the Harbor environment selected for the original job."""
    import importlib.util
    import subprocess
    from . import adapter_environment, load_json

    trial = Path(trial).resolve()
    if not (trial / "result.json").is_file():
        return
    if importlib.util.find_spec("harbor") is not None:
        update_native_result(trial)
        return
    receipt = trial / "quantbench/execution.json"
    interpreter = load_json(receipt).get("harbor_python") if receipt.is_file() else None
    if not interpreter:
        import shutil
        launcher = shutil.which("harbor")
        if not launcher:
            raise RuntimeError("activate the Harbor environment to update the completed trial")
        with open(launcher, "rb") as stream:
            interpreter = stream.readline().decode().strip().removeprefix("#!")
    subprocess.run([interpreter, "-c",
                    "from pathlib import Path; from quant_bench.harbor.summary import update_native_result; "
                    "import sys; update_native_result(Path(sys.argv[1]))", str(trial)], check=True, env=adapter_environment())
