"""Generate one Harbor task package per Quant Bench task YAML."""

import json
import re
from pathlib import Path

from quant_bench.contracts import Task
from quant_bench.harbor import ROOT
from quant_bench.research.protocol import instructions

HERE = Path(__file__).resolve().parent


def generate(*, skill_file=None):
    directory = ROOT / "tasks"
    tasks = {}
    for kind in ("portfolio", "factor", "prediction"):
        for path in sorted((directory / kind).glob("*")):
            if path.suffix not in {".yaml", ".yml"} or not path.is_file():
                continue
            task = Task.load(path)
            if task.kind != kind:
                raise ValueError(f"{path}: expected kind {kind}, got {task.kind}")
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", task.id) or ".." in task.id:
                raise ValueError(f"{path}: invalid Harbor package ID {task.id!r}")
            if task.id in tasks:
                raise ValueError(f"duplicate task ID {task.id}: {tasks[task.id][0]} and {path}")
            tasks[task.id] = path, task

    packages = ROOT / "harbor" / "tasks"
    for path, task in tasks.values():
        folder = packages / task.id
        env = folder / "environment"
        tests = folder / "tests"
        for d in (env, tests):
            d.mkdir(exist_ok=True, parents=True)
        (folder / "instruction.md").write_text(instructions(task, skill_file=skill_file), encoding="utf-8")
        (folder / "task.toml").write_text(f'''schema_version = "1.4"
[task]
name = "quantbench/{task.id}"
version = "1.0.0"
[metadata]
quantbench_yaml = {json.dumps(path.relative_to(directory).as_posix(), ensure_ascii=False)}
[agent]
timeout_sec = {task.timeout_seconds + 120}
[environment]
docker_image = "quant-bench-research:1"
[verifier]
timeout_sec = 1850
''')
        (env / "docker-compose.yaml").write_text(
            "services:\n  main:\n    pull_policy: never\n    user: '0:0'\n    network_mode: none\n"
        )
        (tests / "test.sh").write_bytes((HERE / "test.sh").read_bytes())
        (tests / "test.sh").chmod(0o755)
