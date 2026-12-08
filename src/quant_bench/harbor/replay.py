"""Replay an archived QuantBench submission through Harbor and compare its official metrics."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from . import package_id


def compare_metrics(expected, observed, path="metrics"):
    if type(expected) in (float, int):
        if type(observed) in (float, int) and math.isclose(
            expected, observed, rel_tol=1e-9, abs_tol=1e-12
        ):
            return
    elif (
        isinstance(expected, dict)
        and isinstance(observed, dict)
        and expected.keys() == observed.keys()
    ):
        for key, value in expected.items():
            compare_metrics(value, observed[key], f"{path}.{key}")
        return
    elif (
        isinstance(expected, list)
        and isinstance(observed, list)
        and len(expected) == len(observed)
    ):
        for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
            compare_metrics(left, right, f"{path}[{index}]")
        return
    elif type(expected) is type(observed) and expected == observed:
        return
    raise ValueError(f"{path} mismatch: {expected!r} vs {observed!r}")


def agent_profile(agent):
    kind = agent.get("import_path", "").rsplit(":", 1)[-1]
    if kind == "Configured":
        return (agent.get("kwargs") or {}).get("profile")
    return kind.lower()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("run", type=Path, help="Trusted archived run containing result.json")
    p.add_argument("--harbor", default="harbor")
    p.add_argument("--job-name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument(
        "--reference",
        type=Path,
        help="Scored result.json for the same freeze-only submission",
    )
    p.add_argument("--attempts", type=int, default=1)
    args = p.parse_args()
    run = args.run.resolve()
    src = json.loads((run / "result.json").read_text())
    expected = json.loads(args.reference.read_text()) if args.reference else src
    if expected.get("status") != "scored":
        p.error(
            "metric parity requires a scored record; use --reference with a freeze-only run"
        )
    for key in ("sha256", "task_id", "evaluator", "rules_sha256"):
        if src.get(key) != expected.get(key):
            p.error(f"reference differs in {key}")
    if (
        args.attempts < 1
        or Path(args.job_name).name != args.job_name
        or args.job_name in (".", "..")
    ):
        p.error("choose a job name without path components and at least one attempt")
    task = json.loads((run / "task.json").read_text())
    cfg = json.loads(args.matrix.read_text())
    agent = next((a for a in cfg["agents"] if a.get("model_name") == args.model
                  and agent_profile(a) == src["harness"]), None)
    if agent is None:
        p.error("matrix does not contain the frozen profile and model")
    target = next((entry for entry in cfg["tasks"]
                   if package_id(Path(entry["path"])) == task["id"]), None)
    if target is None:
        p.error(f"matrix does not contain task ID {task['id']}")
    cfg.update(
        agents=[dict(agent, import_path="quant_bench.harbor.agents:Configured",
                     kwargs={"profile": src["harness"], "frozen_run": str(run)})],
        tasks=[target],
        job_name=args.job_name,
        n_attempts=args.attempts,
        n_concurrent_trials=args.attempts,
    )
    jobs_dir = Path(cfg["jobs_dir"])
    jobs_dir.mkdir(parents=True, exist_ok=True)
    config = jobs_dir / (args.job_name + ".json")
    if (jobs_dir / args.job_name).exists():
        p.error("use a new job name to avoid reusing an earlier result")
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    subprocess.run(
        [
            args.harbor,
            "run",
            "-c",
            str(config),
            "--plugin",
            "quant_bench.harbor.summary:ScoreTablePlugin",
        ],
        check=True,
    )
    job = jobs_dir / args.job_name
    results = list(job.glob("*/verifier/result.json"))
    if len(results) != args.attempts:
        raise ValueError(
            f"expected {args.attempts} verifier results; got {len(results)}"
        )
    checks = []
    for path in results:
        out = json.loads(path.read_text())
        if out["status"] != expected["status"]:
            raise ValueError(
                f"status mismatch: {out['status']} vs {expected['status']}"
            )
        compare_metrics(expected["metrics"], out["metrics"])
        if out["market_data_checks"]["changed"]:
            raise ValueError("market data differed")
        checks.append(
            {
                "trial": path.parents[1].name,
                "market_data": out["market_data_checks"],
                "metrics": out["metrics"],
            }
        )
    (job / "parity.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
