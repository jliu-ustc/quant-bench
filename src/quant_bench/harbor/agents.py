"""Harbor external agents using the native QuantBench tool-scoped harness supervisor."""

import asyncio
import json
import os
import shutil
import signal
import time
from collections import Counter
from pathlib import Path

from harbor.agents.base import BaseAgent

from . import ROOT, frozen_run, load_json, package_id, store_json, task_source


class QuantAgent(BaseAgent):
    def __init__(self, *args, frozen_run=None, **kwargs):
        self.frozen_run = Path(frozen_run).resolve() if frozen_run else None
        super().__init__(*args, **kwargs)

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    def command(self, task, options):
        model = self.model_name
        if not model:
            raise ValueError("select a model")
        if self.name() != "deepseekharness" and "/" not in model:
            model = "pjlab/" + model
        if self.name() == "deepseekharness":
            model = model.removeprefix("pjlab/")
        return [os.environ["QB_PYTHON"], "-B", "-m", "quant_bench.cli", "run",
                self.name(), "--config", str(ROOT / "run.yaml"), "--task", str(task),
                "--model", model, *options], {}

    async def run(self, instruction, environment, context):
        task_id = package_id(Path(environment.environment_dir).parent)
        task = task_source(task_id)
        directory = self.logs_dir.resolve().parent / "quantbench"
        directory.mkdir(mode=0o700, exist_ok=True)
        runs = directory / "runs"
        started = time.time()
        if self.frozen_run:
            run = runs / self.frozen_run.name
            shutil.copytree(self.frozen_run, run)
        else:
            public_instruction = directory / "instruction.md"
            public_instruction.write_text(instruction, encoding="utf-8")
            options = ["--runs-dir", str(runs), "--library-dir",
                       os.getenv("QB_HARBOR_FACTOR_LIBRARY", str(ROOT / "factor-library")),
                       "--instruction-file", str(public_instruction), "--freeze-only"]
            if task.parent.name == "factor" and os.getenv("QB_HARBOR_FACTOR_BATCH"):
                options.extend(["--factor-batch", os.environ["QB_HARBOR_FACTOR_BATCH"]])
            if os.getenv("QUANT_BENCH_SNAPSHOT_DIR"):
                options.extend(["--snapshot", os.environ["QUANT_BENCH_SNAPSHOT_DIR"]])
            elif os.getenv("QUANT_BENCH_ONLINE") == "1":
                options.append("--online")
            cmd, extra_env = self.command(task, options)
            with (directory / "console.log").open("wb") as log, public_instruction.open("rb") as prompt:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=ROOT, env={**os.environ, **extra_env}, stdin=prompt,
                    stdout=log,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    await proc.wait()
                finally:
                    if proc.returncode is None:
                        os.killpg(proc.pid, signal.SIGINT)
                        try:
                            await asyncio.wait_for(proc.wait(), 15)
                        except TimeoutError:
                            os.killpg(proc.pid, signal.SIGKILL)
                            await proc.wait()
            run = frozen_run(directory.parent, task_id)
            if run is None:
                if proc.returncode:
                    raise RuntimeError(f"harness exited {proc.returncode}; see {directory}/console.log")
                return
        result = load_json(run / "result.json")
        if not self.frozen_run and proc.returncode and not result.get("submitted"):
            raise RuntimeError(f"harness exited {proc.returncode}; see {directory}/console.log")
        if self.frozen_run and result.get("harness") != self.name():
            raise ValueError("frozen harness does not match Harbor agent")
        events = [
            json.loads(s) for s in (run / "events.jsonl").read_text().splitlines()
        ]
        counts = Counter(e["tool"] for e in events if e["event"] == "tool_call")
        start_agent = next(
            (e["time"] for e in events if e["event"] == "agent_launch"), started
        )
        ended = time.time()
        metadata = {
            "harness": self.name(),
            "model": self.model_name,
            "status": result["status"],
            "tool_counts": dict(counts),
            "usage": result.get("usage"),
            "usage_source": result.get("usage_source"),
            "replay": self.frozen_run is not None,
        }
        if self.frozen_run:
            metadata["archived_usage"] = metadata.pop("usage")
            metadata["archived_usage_source"] = metadata.pop("usage_source")
            metadata["archived_tool_counts"] = metadata.pop("tool_counts")
        else:
            metadata.update(
                prepare_seconds=max(0, start_agent - started),
                agent_seconds=max(0, ended - start_agent),
            )
        context.metadata = metadata
        store_json(directory / "execution.json", metadata)


class External(QuantAgent):
    """Launch a tool-scoped external harness with the public prompt on stdin."""

    def __init__(self, *args, command, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError("command must be a nonempty argv list")
        self.argv = command

    @staticmethod
    def name():
        return "external"

    def command(self, task, options):
        server = {"command": os.environ["QB_PYTHON"],
                  "args": ["-m", "quant_bench.cli", "mcp", str(task), *options]}
        return self.argv, {"QUANT_BENCH_MCP": json.dumps(server),
                           "QUANT_BENCH_MODEL": self.model_name or ""}


class Pi(QuantAgent):
    @staticmethod
    def name():
        return "pi"


class DataElf(QuantAgent):
    @staticmethod
    def name():
        return "dataelf"


class DeepSeekHarness(QuantAgent):
    @staticmethod
    def name():
        return "deepseekharness"
