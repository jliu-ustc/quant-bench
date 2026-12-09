"""Run the same trial grader as the standalone retry command."""
import asyncio
import os
from pathlib import Path

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

from . import load_json, package_config


class QuantBenchVerifier(BaseVerifier):
    async def verify(self):
        trial = self.trial_paths.trial_dir.resolve()
        output = self.trial_paths.verifier_dir
        output.mkdir(parents=True, exist_ok=True)
        with (output / "grade.log").open("w") as log:
            proc = await asyncio.create_subprocess_exec(os.environ["QB_PYTHON"], "-m", "quant_bench.cli",
                    "grade", "--trial", str(trial), stdout=log, stderr=asyncio.subprocess.STDOUT)
            try:
                await asyncio.wait_for(proc.wait(), package_config(self.task.paths.task_dir)["verifier"]["timeout_sec"])
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        if proc.returncode:
            raise RuntimeError(f"grading failed; see {output}/grade.log")
        return VerifierResult(rewards=load_json(output / "reward.json"))
