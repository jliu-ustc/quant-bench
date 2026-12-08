"""Generate one Harbor task package per Quant Bench task YAML."""

import json
import os
import re
from pathlib import Path

import yaml

from ..walk_forward import expand

from quant_bench.contracts import Task, TASK_KINDS
from quant_bench.harbor import ROOT
from quant_bench.research.protocol import instructions
from quant_bench.research.gpu import eligible

HERE = Path(__file__).resolve().parent


def generate(*, skill_file=None):
    directories = (ROOT / "tasks", ROOT / "examples")
    tasks = {}
    for kind in TASK_KINDS:
        paths = (p for directory in directories for p in (directory / kind).glob("*"))
        for path in sorted(paths):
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

    generated = {}
    for _, base in list(tasks.values()):
        for task in expand(base):
            if not task.walk_forward_fold:
                continue
            if task.id in tasks:
                raise ValueError(f"duplicate task ID {task.id}")
            path = ROOT / "harbor" / ".walk_forward" / (task.id + ".yaml")
            cfg = task.model_dump(mode="json", exclude_none=True)
            if task.factor_library_path:
                cfg["factor_library_path"] = os.path.relpath(task.factor_library_path, path.parent)
                if task.prediction_inputs == "bars":
                    cfg.pop("prediction_inputs")
            generated[path] = yaml.safe_dump(cfg, sort_keys=False)
            tasks[task.id] = path, task

    # Validate every reference before publishing any package.
    for _, task in tasks.values():
        if task.diagnosis == "fraction":
            from .preflight import check_fraction
            check_fraction(task, ROOT)
    for path, contents in generated.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    packages = ROOT / "harbor" / "tasks"
    for path, task in tasks.values():
        source_root = path.relative_to(ROOT).parts[0]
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
quantbench_root = {json.dumps(source_root)}
quantbench_yaml = {json.dumps(path.relative_to(ROOT / source_root).as_posix(), ensure_ascii=False)}
[agent]
timeout_sec = {task.timeout_seconds + 120 + (1800 if eligible(task) else 0)}
[environment]
docker_image = "quant-bench-research:{task.version}"
[verifier]
timeout_sec = {task.grading_seconds + 120 if task.version == 2 else 1850}
''')
        (env / "docker-compose.yaml").write_text(
            "services:\n  main:\n    pull_policy: never\n    user: '0:0'\n    network_mode: none\n"
        )
        (tests / "test.sh").write_bytes((HERE / "test.sh").read_bytes())
        (tests / "test.sh").chmod(0o755)
