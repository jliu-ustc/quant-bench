"""Harbor external agents using the native QuantBench tool-scoped harness supervisor."""

import asyncio
import json
import os
import signal
import sys
import shutil
import time
from collections import Counter
from pathlib import Path

from harbor.agents.base import BaseAgent

from ..agent.supervision import wait_for_agent
from . import load_json, package_id, store_json


class QuantAgent(BaseAgent):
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
                env=os.environ.copy(),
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
            if service.returncode and not (directory.parent / "submission").is_dir():
                raise RuntimeError(f"session exit {service.returncode}, see {directory}/console.log")

    async def run(self, instruction, environment, context):
        task_id = package_id(Path(environment.environment_dir).parent)
        task = self.logs_dir.resolve().parent.parent.parent / "tasks" / task_id / "task.yaml"
        directory = self.logs_dir.resolve().parent / "quantbench"
        directory.mkdir(mode=0o700, exist_ok=True)
        runs = directory / "runs"
        started = time.time()
        public_instruction = directory / "instruction.md"
        public_instruction.write_text(instruction, encoding="utf-8")
        await self.launch(task, directory, public_instruction)
        path = directory / "execution.json"
        metadata = load_json(path)
        events = [json.loads(line) for p in runs.glob("*/events.jsonl") for line in p.read_text().splitlines()]
        metadata["tool_counts"] = dict(Counter(e["tool"] for e in events if e["event"] == "tool_call"))
        launched = next((e["time"] for e in events if e["event"] == "agent_launch"), started)
        metadata.update(prepare_seconds=max(0, launched-started), agent_seconds=max(0, time.time()-launched))
        metadata["harbor_python"] = sys.executable
        context.metadata = metadata
        store_json(directory / "execution.json", metadata)
        for archive in runs.glob("*/submissions"):
            shutil.rmtree(archive)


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
