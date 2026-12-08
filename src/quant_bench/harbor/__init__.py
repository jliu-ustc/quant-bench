"""Shared paths for the single-host Harbor integration."""

import json
import os
import tomllib
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def package_config(folder):
    with (folder / "task.toml").open("rb") as stream:
        return tomllib.load(stream)


def package_id(folder):
    return package_config(folder)["task"]["name"].split("/", 1)[1]


def store_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def load_json(path):
    return json.loads(path.read_text())


def adapter_environment():
    """Let a separate Harbor interpreter import the adapters from this source checkout."""
    env = os.environ.copy()
    source = Path(__file__).resolve().parents[2]
    if source.name == "src" and (source.parent / "pyproject.toml").is_file():
        search = env.get("PYTHONPATH", "").split(os.pathsep)
        env["PYTHONPATH"] = os.pathsep.join([str(source), *(p for p in search if p and p != str(source))])
    return env
