"""Shared paths for the single-host Harbor integration."""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def package_config(folder):
    with (folder / "task.toml").open("rb") as stream:
        return tomllib.load(stream)


def package_id(folder):
    return package_config(folder)["task"]["name"].split("/", 1)[1]


def task_source(task_id):
    # Resolve against the installed operator-owned task packages.
    metadata = package_config(ROOT / "harbor" / "tasks" / task_id)["metadata"]
    # Older packages stored only a path relative to tasks/.
    root = metadata.get("quantbench_root", "tasks")
    path = Path(metadata["quantbench_yaml"])
    if (root not in ("tasks", "examples", "harbor") or path.is_absolute()
            or len(path.parts) != 2 or ".." in path.parts
            or (root == "harbor" and path.parent.name != ".walk_forward")):
        raise ValueError(f"invalid task source for {task_id}")
    return ROOT / root / path


def store_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def frozen_run(trial, task_id):
    records = list((trial / "quantbench/runs").glob("*/result.json"))
    if not records:
        return None
    if len(records) != 1:
        raise ValueError("expected one Quant Bench run in this Harbor trial")
    if load_json(records[0]).get("task_id") != task_id:
        raise ValueError("frozen task ID differs from Harbor task")
    return records[0].parent
