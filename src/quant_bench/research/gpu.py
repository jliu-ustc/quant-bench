"""Run-scoped GPU resources. A job can see only its copy of the CPU training mounts."""
import hashlib
import io
import json
import re
from pathlib import Path
import shutil
import subprocess
import tarfile
import threading
import time
import uuid

from ..contracts import CandidateError
from .gpu_backend import ACTIVE, JobSpec, JobStatus as State, backend_for, metadata


DEFAULTS = dict(gpu_count=1, max_jobs=5, max_concurrent_jobs=1, timeout_seconds=1800,
                total_gpu_seconds=3600, max_queue_pause_seconds=1800, max_output_mib=64)
TOOLS = ("submit_gpu_job", "get_gpu_job", "cancel_gpu_job", "wait_gpu_job")


def eligible(task):
    return task.version == 2 and task.diagnosis not in ("audit", "repair")


def configure(raw, directory):
    if not raw:
        return None
    if not isinstance(raw, dict) or type(raw.get("enabled")) is not bool:
        raise ValueError("gpu.enabled must be a boolean")
    if not raw["enabled"]:
        return None
    unknown = set(raw) - DEFAULTS.keys() - {"enabled", "backend", "backends"}
    if unknown:
        raise ValueError("unknown GPU settings: " + str(sorted(unknown)))
    limits = {k: raw.get(k, v) for k, v in DEFAULTS.items()}
    for key, value in limits.items():
        if type(value) is not int or value < (0 if key == "max_queue_pause_seconds" else 1):
            raise ValueError("invalid GPU limit " + key)
    if limits["max_queue_pause_seconds"] > 1800 or limits["gpu_count"] != 1 or limits["max_concurrent_jobs"] != 1:
        raise ValueError("single GPU and one concurrent job required, queue allowance at most 1800s")
    name = raw["backend"]
    cfg = dict(raw["backends"][name])
    cfg["root"] = (directory / cfg["root"]).resolve()
    return dict(name=name, config=cfg, limits=limits)


def deliver(container, name, files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path, data in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    script = """import pathlib,sys,tarfile
root=pathlib.Path('/work/gpu_outputs')
root.mkdir(exist_ok=True)
assert not root.is_symlink()
dest=root/sys.argv[1]
dest.mkdir()
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|') as t:
    t.extractall(dest,filter='data')
"""
    subprocess.run(["docker","exec","-i",container,"python","-I","-c",script,name],
                   input=buffer.getvalue(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, timeout=30)


class GPUManager:
    def __init__(self, run, settings):
        self.run = run
        self.limits = settings["limits"]
        self.name = settings["name"]
        self.cfg = settings["config"]
        self.backend = backend_for(self.cfg)
        self.jobs = {}
        self.paused = 0.
        self.waiting = None
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.monitor = None
        self.on_deadline = None

    @property
    def allowance(self):
        return self.limits["max_queue_pause_seconds"]

    @property
    def credit(self):
        return min(self.allowance, self.paused + (0 if self.waiting is None else time.monotonic()-self.waiting))

    @property
    def used(self):
        return sum(j["seconds"] for j in self.jobs.values())

    def usage(self):
        return dict(backend=self.name, limits=self.limits, gpu_seconds=self.used, queue_pause=self.credit,
                    jobs=[{k:v for k,v in j.items() if k not in {"root","start","remote"}} for j in self.jobs.values()])

    def _active(self):
        return next((j for j in self.jobs.values() if j["status"] in ACTIVE), None)

    def _poll(self):
        while not self.stop.wait(5):
            with self.lock:
                j = self._active()
                if j is None:
                    continue
                try:
                    self.refresh(j)
                except Exception:
                    j["errors"] = j.get("errors", 0) + 1
                    if j["errors"] >= 3:
                        try:
                            self.cancel(j, State.FAILED)
                        except Exception:
                            pass

    def charge(self, j):
        meta = metadata(j["root"])
        if meta.get("start_time") and j["start"] is None:
            j["start"] = time.monotonic() - max(0., time.time()-meta["start_time"])
        if j["start"] is not None:
            j["seconds"] = max(0., meta.get("elapsed", time.monotonic()-j["start"]))
        elif "elapsed" in meta:
            j["seconds"] = max(0., meta["elapsed"])
        j["worker"] = meta
        return meta

    def cancel(self, j, state):
        if j["status"] in ACTIVE:
            self.backend.cancel(j["remote"])
            self.charge(j)
            j["status"] = state

    def refresh(self, j):
        if j["status"] not in ACTIVE:
            return
        try:
            state = self.backend.status(j["remote"])
        except (subprocess.TimeoutExpired, RuntimeError, OSError):
            # A delayed scheduler reply says nothing about training success. Never
            # discard staged outputs or double-submit on a lost status response.
            j["query_failures"] = j.get("query_failures", 0) + 1
            j["stale"] = True
            info = self.charge(j)
            if info.get("start_time"):
                j["status"] = State.RUNNING
            if "exit_code" not in info and j["seconds"] >= j["timeout"]:
                self.cancel(j, State.TIMEOUT)
            return
        j.pop("stale", None)
        info = self.charge(j)
        j["errors"] = 0
        if state == State.RUNNING and j["start"] is None:
            j["start"] = time.monotonic()
        if state in ACTIVE and (j["seconds"] >= j["timeout"] or self.used >= self.limits["total_gpu_seconds"]):
            self.cancel(j, State.TIMEOUT)
            return
        if state in ACTIVE:
            j["status"] = State.RUNNING if info.get("start_time") else state
            return
        j["status"] = State.TIMEOUT if info.get("timeout") else state
        if state == State.SUCCEEDED and j["status"] == State.SUCCEEDED:
            try:
                files = self.backend.collect(j["remote"])
                self.charge(j)
                deliver(self.run.research.name, j["job_id"], files)
                j["outputs"] = {p:hashlib.sha256(v).hexdigest() for p,v in files.items()}
            except Exception:
                j.update(status=State.FAILED, error="GPU isolation, output quota or transfer check failed")
        if j["status"] == State.FAILED and not info.get("isolated"):
            j["error"] = "GPU worker could not start safely. Continue on CPU."

    def submit(self, bundle_dir, seed=1207):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise CandidateError("seed must be a uint32")
        if self._active():
            raise CandidateError("GPU job already active")
        left = int(self.limits["total_gpu_seconds"] - self.used)
        if left <= 0 or len(self.jobs) >= self.limits["max_jobs"]:
            raise CandidateError("GPU budget exhausted")
        name = "qb-" + uuid.uuid4().hex[:20]
        root = self.cfg["root"]/name
        root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        root.mkdir(mode=0o700)
        timeout = min(self.limits["timeout_seconds"], left)
        cap = self.limits["max_output_mib"] << 20
        try:
            research = self.run.research
            digest = research.snapshot(bundle_dir, root/"code", ("train.py",))
            for src, dest in research.mounts:
                target = root/"input"/Path(dest).relative_to("/data")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
            for tree in (root/"input", root/"code"):
                for item in [tree, *tree.rglob("*")]:
                    item.chmod(0o755 if item.is_dir() else 0o444)
            (root/"output").mkdir()
            shutil.copyfile(Path(__file__).with_name("gpu_worker.py"), root/"worker.py")
            (root/"limits.json").write_text(json.dumps(dict(seed=seed, timeout=timeout, max_output_bytes=cap)))
            root.chmod(0o711)
            research.remaining()
            worker_digest = hashlib.sha256((root/"worker.py").read_bytes()).hexdigest()
            remote = self.backend.submit(JobSpec(name, root, timeout, cap))
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise
        image = str(self.cfg.get("params", {}).get("image",""))
        digest_match = re.search(r"@(sha256:[a-f0-9]{64})$",image)
        self.jobs[name] = dict(root=root, remote=remote, job_id=name, status=State.QUEUED,
                               image_digest=digest_match[1] if digest_match else None,
                               worker_sha256=worker_digest,
                               seed=seed, code_sha256=digest, seconds=0., start=None, timeout=timeout,
                               image=image)
        if self.monitor is None:
            self.monitor = threading.Thread(target=self._poll, daemon=True)
            self.monitor.start()
        return self.jobs[name]

    def wait(self, j, seconds):
        if type(seconds) is not int or not 1 <= seconds <= 60:
            raise CandidateError("seconds must be 1..60")
        end = time.monotonic()+seconds
        while j["status"] in ACTIVE and time.monotonic() < end:
            self.run.research.remaining()
            if j["status"] == State.QUEUED and self.credit < self.allowance:
                self.waiting = time.monotonic()
                if self.on_deadline:
                    self.on_deadline(self.run.started+self.run.task.timeout_seconds+self.allowance)
            try:
                if self.stop.wait(max(0., min(5., end-time.monotonic()))):
                    break
                self.refresh(j)
            finally:
                if self.waiting is not None:
                    # A job can start between polls. Use its trusted start time
                    # to avoid pausing for the running part of this wait.
                    until = j["start"] if j["start"] is not None else time.monotonic()
                    self.paused = min(self.allowance, self.paused + max(0., until-self.waiting))
                    self.waiting = None
                    if self.on_deadline:
                        self.on_deadline(self.run.deadline)

    def call(self, tool, **args):
        with self.lock:
            self.run.research.remaining()
            if self.stop.is_set():
                raise CandidateError("GPU session closed")
            try:
                if tool == "submit_gpu_job":
                    j = self.submit(**args)
                else:
                    j = self.jobs.get(args["job_id"])
                    if j is None:
                        raise CandidateError("unknown GPU job")
                    if tool == "cancel_gpu_job":
                        self.cancel(j, State.CANCELLED)
                    else:
                        self.refresh(j)
                        if tool == "wait_gpu_job":
                            self.wait(j, args.get("seconds", 20))
                result = dict(job_id=j["job_id"], status=j["status"], gpu_seconds=j["seconds"],
                              remaining_gpu_seconds=max(0, self.limits["total_gpu_seconds"]-self.used),
                              remaining_jobs=self.limits["max_jobs"]-len(self.jobs),
                              remaining_queue_pause_seconds=self.allowance-self.credit,
                              remaining_seconds=max(0, self.run.deadline-time.monotonic()))
                if j.get("stale"):
                    result["status_pending"] = True
                if "error" in j:
                    result["error"] = j["error"]
                if "outputs" in j:
                    result["output_dir"] = "/work/gpu_outputs/"+j["job_id"]
                if tool in ("get_gpu_job", "wait_gpu_job"):
                    result["logs"] = self.backend.logs(j["remote"])[-8192:]
                return result
            except CandidateError:
                raise
            except Exception as exc:
                raise CandidateError("GPU operation failed. Check status or continue on CPU.") from exc

    def close(self):
        self.stop.set()
        with self.lock:
            j = self._active()
            if j:
                for _ in range(3):
                    try:
                        self.cancel(j, State.CANCELLED)
                        j.pop("error", None)
                        break
                    except Exception:
                        j["error"] = "scheduler cancellation unconfirmed"
            for job in self.jobs.values():
                if job["status"] not in ACTIVE:
                    shutil.rmtree(job["root"], ignore_errors=True)
