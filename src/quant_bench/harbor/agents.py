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

from ..agent.supervision import wait_for_agent
from . import ROOT, frozen_run, load_json, package_id, store_json, task_source


class QuantAgent(BaseAgent):
    def __init__(self, *args, frozen_run=None, **kwargs):
        self.frozen_run = Path(frozen_run).resolve() if frozen_run else None
        super().__init__(*args, **kwargs)

    @property
    def profile_name(self):
        return self.name()

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def launch(self, task, directory, instruction):
        """Harbor owns the native process. The service only holds the MCP session."""
        if not self.model_name and self.name() not in ("external", "configured"):
            raise ValueError("select a model")
        with (directory / "console.log").open("wb") as log:
            service = await asyncio.create_subprocess_exec(
                os.environ["QB_PYTHON"], "-B", "-m", "quant_bench.harbor.session",
                str(task), str(directory), self.profile_name, self.model_name or "",
                cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=log, limit=2**20)
            proc, status = None, "agent_error"
            try:
                service.stdin.write((json.dumps(getattr(self, "argv", None)) + "\n").encode())
                line = await service.stdout.readline()
                if not line:
                    raise RuntimeError(f"MCP session failed, see {directory}/console.log")
                launch = json.loads(line)
                root = Path(launch["workspace"]).parent
                with (root / "agent.log").open("wb") as out, (root / "stderr").open("wb") as err, instruction.open("rb") as prompt:
                    proc = await asyncio.create_subprocess_exec(
                        *launch["argv"], cwd=launch["workspace"], env=launch["env"],
                        stdin=prompt if launch["stdin_prompt"] else asyncio.subprocess.DEVNULL,
                        stdout=out, stderr=err, start_new_session=True)
                    status = await wait_for_agent(proc, service.stdout, launch["remaining"])
            finally:
                if proc is not None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    await proc.wait()
                if service.returncode is None:
                    try:
                        service.stdin.write((status + "\n").encode())
                        await service.stdin.drain()
                    except (ConnectionError, BrokenPipeError):
                        pass
                    service.stdin.close()
                try:
                    await asyncio.wait_for(service.wait(), 45)
                except asyncio.TimeoutError:
                    service.kill()
                    await service.wait()
            if service.returncode:
                raise RuntimeError(f"session exit {service.returncode}, see {directory}/console.log")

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
            await self.launch(task, directory, public_instruction)
            run = frozen_run(directory.parent, task_id)
            if run is None:
                raise RuntimeError(f"missing session result, see {directory}/console.log")
        result = load_json(run / "result.json")
        if self.frozen_run and result.get("harness") != self.profile_name:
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
            "harness": self.profile_name,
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


class Configured(QuantAgent):
    """Select an operator-owned YAML profile. Harbor never needs its credentials."""

    def __init__(self, *args, profile, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(profile, str) or not profile:
            raise ValueError("expected a named run.yaml profile")
        self._profile = profile

    @property
    def profile_name(self):
        return self._profile

    @staticmethod
    def name():
        return "configured"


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
