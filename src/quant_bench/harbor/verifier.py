"""Grade the frozen answer in the trial directory supplied by Harbor."""
import asyncio
import math
import os
import time

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from . import ROOT, package_config, frozen_run, load_json, package_id, store_json, task_source


class QuantBenchVerifier(BaseVerifier):
    async def verify(self):
        trial = self.trial_paths.trial_dir.resolve()
        output = self.trial_paths.verifier_dir
        output.mkdir(parents=True, exist_ok=True)
        task_id = package_id(self.task.paths.task_dir)
        started = time.monotonic()
        try:
            frozen = frozen_run(trial, task_id)
            if frozen is None:
                result = {"task_id": task_id, "submitted": False, "status": "no_submission",
                          "scoring_status": "not_started"}
            else:
                with (output / "grade.log").open("w") as log:
                    grade_cmd = [
                        os.environ["QB_PYTHON"], "-m", "quant_bench.cli", "grade",
                        "--task", str(task_source(task_id)), "--frozen-run", str(frozen),
                        "--output", str(output.resolve()),
                    ]
                    ref = frozen / "snapshot-ref.json"
                    if ref.exists():
                        snapshot = load_json(ref)
                        grade_cmd.extend(["--snapshot", snapshot["snapshot_path"]])
                    else:
                        grade_cmd.append("--online")
                    process = await asyncio.create_subprocess_exec(
                        *grade_cmd, cwd=ROOT,
                        stdout=log, stderr=asyncio.subprocess.STDOUT,
                    )
                    try:
                        config = package_config(self.task.paths.task_dir)
                        limit = config["verifier"]["timeout_sec"]
                        contract = load_json(frozen / "task.json")
                        await asyncio.wait_for(process.wait(), contract["grading_seconds"] if contract["version"] == 2 else limit)
                    finally:
                        if process.returncode is None:
                            process.kill()
                            await process.wait()
                if process.returncode:
                    raise RuntimeError(f"grading exited {process.returncode}; see {output}/grade.log")
                result = load_json(output / "result.json")
            metadata = trial / "quantbench/execution.json"
            result["execution"] = load_json(metadata) if metadata.is_file() else {}
            result["execution"]["verification_seconds"] = time.monotonic() - started
            reward = {"submitted": int(result["submitted"]), "scored": int(result["scoring_status"] == "scored")}
            metric = result.get("primary_metric")
            metrics = result.get("metrics") or {}
            if metric and metrics.get(metric) is not None:
                reward["score"] = metrics[metric]
            reward.update({key: value for key, value in metrics.items() if key != "mse"
                           and type(value) in (int, float) and math.isfinite(value)})
            store_json(output / "result.json", result)
            store_json(output / "reward.json", reward)
            return VerifierResult(rewards=reward)
        except Exception as exc:
            store_json(output / "result.json", {"task_id": task_id, "status": "infrastructure_failure",
                       "scoring_status": "failed", "failure_stage": "hidden_scoring", "error": str(exc)})
            raise
