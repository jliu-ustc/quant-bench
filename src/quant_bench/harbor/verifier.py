"""Grade the frozen answer in the trial directory supplied by Harbor."""
import asyncio
import math
import os
import time

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from . import ROOT, frozen_run, load_json, package_id, store_json, task_source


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
                    if os.getenv("QUANT_BENCH_SNAPSHOT_DIR"):
                        grade_cmd.extend(["--snapshot", os.environ["QUANT_BENCH_SNAPSHOT_DIR"]])
                    elif os.getenv("QUANT_BENCH_ONLINE") == "1" or not (frozen / "snapshot-ref.json").is_file():
                        grade_cmd.append("--online")
                    process = await asyncio.create_subprocess_exec(
                        *grade_cmd, cwd=ROOT,
                        stdout=log, stderr=asyncio.subprocess.STDOUT,
                    )
                    try:
                        await process.wait()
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
            reward.update({key: value for key, value in (result.get("metrics") or {}).items()
                           if type(value) in (int, float) and math.isfinite(value)})
            store_json(output / "result.json", result)
            store_json(output / "reward.json", reward)
            return VerifierResult(rewards=reward)
        except Exception as exc:
            store_json(output / "result.json", {"task_id": task_id, "status": "infrastructure_failure",
                       "scoring_status": "failed", "failure_stage": "hidden_scoring", "error": str(exc)})
            raise
