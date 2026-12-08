"""Summarize all started Harbor trials, including failures without a verifier reward."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def duration(a, b):
    if a and b:
        start = datetime.fromisoformat(a.replace("Z", "+00:00"))
        end = datetime.fromisoformat(b.replace("Z", "+00:00"))
        return (end - start).total_seconds()


def summarize(job):
    rows = []
    for directory in sorted(p.parent for p in job.glob("*/config.json")):

        def read(rel, directory=directory):
            path = directory / rel
            return json.loads(path.read_text()) if path.is_file() else {}

        trial = read("result.json")
        bench = read("verifier/result.json")
        details = bench.get("execution") or read("quantbench/execution.json") or read("agent/quantbench.json")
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
        rows.append(
            {
                "trial": directory.name,
                "status": status,
                "failure_stage": failure_stage,
                "harbor_exception": exception_type,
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
                "replay": details.get("replay"),
            }
        )
    counts = Counter(r["status"] for r in rows)
    return {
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
        f"QuantBench · {job.name} · 已评分 {summary['scored']}/{summary['started']} 场",
        file=stream,
    )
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
            label = "本次复评耗时" if row["replay"] else "端到端耗时"
            info.append((label, f"{row['end_to_end_seconds']:.2f} 秒"))
        if row["replay"]:
            tokens = execution.get("archived_usage", result.get("usage"))
            if tokens is not None:
                info.append(("原实验 token", f"{tokens:,}"))
        elif row["usage"] is not None:
            info.append(("本次 token", f"{row['usage']:,}"))
        if row["error"]:
            info.append(("错误", row["error"]))
        print_score_table(result, stream, run_info=info)


class ScoreTablePlugin:
    """Harbor's job hook prints QuantBench scores after the built-in summary."""

    async def on_job_start(self, job):
        self.directory = job.job_dir

    async def on_job_end(self, job_result):
        print_job_scores(self.directory, sys.stdout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(summarize(parser.parse_args().job), ensure_ascii=False, indent=2))
