"""Only trusted operator configuration crosses the scheduler boundary."""
from dataclasses import dataclass
from enum import StrEnum
import importlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from typing import Protocol


class JobStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"


ACTIVE = {JobStatus.QUEUED, JobStatus.RUNNING}


@dataclass(frozen=True)
class JobSpec:
    name: str
    root: Path
    timeout: int
    max_output_bytes: int


Artifacts = dict[str, bytes]


class GPUBackend(Protocol):
    def submit(self, job_spec: JobSpec) -> str: ...
    def status(self, job_id: str) -> JobStatus: ...
    def logs(self, job_id: str) -> str: ...
    def cancel(self, job_id: str) -> None: ...
    def collect(self, job_id: str) -> Artifacts: ...


def metadata(root):
    try:
        return json.loads((root/"metadata.json").read_text())
    except FileNotFoundError:
        return {}


def read_outputs(folder, limit):
    files = {}
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("missing GPU output directory")
    for i, path in enumerate(folder.rglob("*")):
        info = path.lstat()
        name = path.relative_to(folder).as_posix()
        if i >= 1024 or len(name) > 512:
            raise ValueError("GPU output entry limit")
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("invalid or oversized GPU output")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
            files[name] = f.read(limit + 1)
        limit -= len(files[name])
        if limit < 0:
            raise ValueError("GPU output quota exceeded")
    return files


class CLIBackend:
    """Templates, state mapping and shared-storage layout belong to the operator."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.specs = {}
        self.commands = cfg["commands"]
        if not {"submit", "status", "cancel"} <= self.commands.keys():
            raise ValueError("missing GPU commands")
        for cmd in self.commands.values():
            if not isinstance(cmd, list) or not cmd or not all(isinstance(s, str) for s in cmd):
                raise ValueError("GPU commands require argument arrays")
        self.job = re.compile(cfg["job_pattern"])
        self.state = re.compile(cfg["state_pattern"])
        self.states = {key.lower(): JobStatus(value) for key, value in cfg["states"].items()}

    def invoke(self, op, spec, job_id=""):
        values = dict(self.cfg.get("params", {}), name=spec.name, job_id=job_id,
                      root=str(spec.root), timeout=spec.timeout,
                      mount=self.cfg.get("storage_uri","").rstrip("/") + "/" + spec.name)
        argv = [s.format_map(values) for s in self.commands[op]]
        timeout = self.cfg.get("submit_timeout_seconds", 120) if op == "submit" else 15
        result = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=timeout, text=True, errors="replace")
        if result.returncode:
            raise RuntimeError("scheduler " + op + " failed")
        return result.stdout[-65536:]

    def submit(self, job_spec):
        if "stage" in self.commands:
            self.invoke("stage", job_spec)
        try:
            raw = self.invoke("submit", job_spec)
            match = self.job.search(raw)
            if not match or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", match[1]):
                raise RuntimeError("unrecognized scheduler id")
        except Exception:
            # A transport timeout can follow a successful submission. On schedulers
            # with operator-chosen IDs, revoke the unique name before dropping it.
            if self.cfg.get("id_is_name"):
                self.invoke("cancel", job_spec, job_spec.name)
            raise
        job_id = match[1]
        self.specs[job_id] = job_spec
        return job_id

    def status(self, job_id):
        for op in ("status", "history"):
            if op not in self.commands:
                continue
            try:
                raw = self.invoke(op, self.specs[job_id], job_id)
            except (RuntimeError, subprocess.TimeoutExpired, OSError):
                continue
            match = self.state.search(raw)
            if match and match[1].lower() in self.states:
                return self.states[match[1].lower()]
        raise RuntimeError("unrecognized scheduler state")

    def logs(self, job_id):
        # Scheduler diagnostics can contain operator information. Read only worker stdout.
        spec = self.specs[job_id]
        if "logs" in self.commands:
            # Trusted sync command, never forward raw scheduler stdout.
            self.invoke("logs", spec, job_id)
        path = spec.root/"train.log"
        if not path.exists():
            return ""
        with path.open("rb") as stream:
            if stream.readline(32).strip() != b"QB_ISOLATED":
                return ""
            stream.seek(max(stream.tell(), path.stat().st_size - 8192))
            return stream.read(8192).decode(errors="replace")

    def cancel(self, job_id):
        self.invoke("cancel", self.specs[job_id], job_id)

    def collect(self, job_id):
        spec = self.specs[job_id]
        if "collect" in self.commands:
            self.invoke("collect", spec, job_id)
        info = metadata(spec.root)
        if not info.get("isolated") or info.get("exit_code") != 0 or info.get("timeout"):
            raise ValueError("GPU worker isolation or completion check failed")
        return read_outputs(spec.root/"output", spec.max_output_bytes)


def backend_for(cfg):
    if cfg["type"] == "cli":
        return CLIBackend(cfg)
    module, factory = cfg["type"].split(":")
    return getattr(importlib.import_module(module), factory)(cfg)
