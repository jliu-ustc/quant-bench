"""One private training container per run; a new read-only inference environment per score."""
import asyncio
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import time
import uuid

from quant_bench.contracts import CandidateError, PYTHON_BUDGET_EXHAUSTED
from quant_bench.data.session import FIELDS
from quant_bench.data.session import member_rows
from quant_bench.evaluation.factor.expressions import factor_bars
from quant_bench.evaluation.metrics import open_to_open_returns

IMAGE = "quant-bench-research:1"
MAX_BUNDLE = 32 << 20
TRIAL_REPORTS = Path("reports/trials")


async def capture(command, payload, timeout, limit):
    """Drain even noisy experiments with bounded host memory."""
    proc = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                                               stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    async def communicate():
        try:
            proc.stdin.write(payload)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            proc.stdin.close()
        data = bytearray()
        total = 0
        while chunk := await proc.stdout.read(65536):
            total += len(chunk)
            data.extend(chunk[:max(0, limit - len(data))])
        return await proc.wait(), bytes(data), total > limit
    try:
        return await asyncio.wait_for(communicate(), timeout)
    finally:
        if proc.returncode is None:
            proc.kill()
            # Keep draining the subprocess pipe after cancellation.
            while await proc.stdout.read(65536):
                pass
            await proc.wait()


def container_cmd(image, name, seconds, mounts):
    cmd = ["docker", "run", "--rm", "-d", "--name", name, "--network", "none", "--read-only",
           "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--cpus", "1", "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "128",
           "--log-driver", "none", "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m,mode=1777",
           "--tmpfs", "/work:rw,nosuid,nodev,size=128m,uid=65534,gid=65534,mode=0700",
           "--workdir", "/work", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1",
           "-e", "MKL_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1"]
    for src, dest in mounts:
        cmd.extend(["--mount", f"type=bind,source={src.resolve()},target={dest},readonly"])
    return [*cmd, image, "sleep", str(math.ceil(seconds))]


@contextmanager
def container(image, seconds, mounts):
    name = "qb-" + uuid.uuid4().hex
    try:
        subprocess.run(container_cmd(image, name, seconds + 15, mounts), check=True,
                       stdout=subprocess.DEVNULL, timeout=min(seconds, 30))
        yield name
    finally:
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=30)


def extract_snapshot(raw, dest, entries_required=("predict.py",)):
    """Only plain files/directories from the agent may enter a run artifact."""
    entries = 0
    size = 0
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as archive:
        for item in archive:
            path = PurePosixPath(item.name)
            if path.is_absolute() or ".." in path.parts or len(item.name) > 512:
                raise CandidateError("invalid bundle path")
            if not path.parts and item.isdir():
                continue
            entries += 1
            size += item.size
            if entries > 1024 or size > MAX_BUNDLE or path in seen:
                raise CandidateError("invalid or oversized bundle")
            seen.add(path)
            target = dest / path
            if item.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.isreg() and not item.issparse():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(archive.extractfile(item).read())
                target.chmod(0o444)
            else:
                raise CandidateError("bundle must contain only regular files and directories")
    for required in entries_required:
        if not (dest / required).is_file():
            raise CandidateError(f"bundle needs {required}")
    for folder in dest.rglob("*"):
        if folder.is_dir():
            folder.chmod(0o755)
    return bundle_digest(dest)


def bundle_digest(dest):
    digest = hashlib.sha256()
    for item in sorted(dest.rglob("*")):
        name = item.relative_to(dest).as_posix()
        if item.is_symlink() or not (item.is_dir() or item.is_file()):
            raise CandidateError("invalid bundle entry")
        if item.is_dir():
            digest.update(json.dumps(["directory", name]).encode())
        else:
            digest.update(json.dumps(["file", name, item.stat().st_size]).encode())
            digest.update(item.read_bytes())
    return digest.hexdigest()


class Research:
    def __init__(self, run):
        self.run = run
        self.python_calls = 0
        self.name = None
        self.scope = None
        self.temp = None
        self.image = None

    def remaining(self):
        seconds = getattr(self.run, "deadline", self.run.started + self.run.task.timeout_seconds) - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("research time exhausted")
        return seconds

    def resolve_image(self):
        if self.image is None:
            tag = (os.environ.get("QUANT_BENCH_IMAGE_V2", "quant-bench-research:2") if self.run.task.version == 2 else os.environ.get("QUANT_BENCH_IMAGE", IMAGE))
            try:
                self.image = subprocess.check_output(
                    ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
                    text=True, stderr=subprocess.PIPE, timeout=15,
                ).strip()
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f"Prediction requires a working Docker Engine and local image {tag}") from exc
        return self.image

    def start(self):
        if self.name is not None:
            return
        self.resolve_image()
        bars = self.run.session.partition("train")
        if self.run.task.end_to_end_level:
            from ..evaluation.end_to_end import inputs
            panel = inputs(self.run.session, "train")
            filename = "features.csv" if self.run.task.feature_library else "bars.csv"
        elif self.run.task.prediction_level:
            from ..evaluation.prediction import train_table
            panel = train_table(self.run.session)
            filename = "features.csv"
        elif self.run.task.feature_library:
            panel = self.run.session.prediction_features("train").copy()
            filename = "features.csv" if self.run.task.version == 2 else self.run.task.feature_library.filename
        else:
            panel = factor_bars(bars) if self.run.task.kind == "factor" else bars[list(FIELDS)].copy()
            filename = "bars.csv"
        if not self.run.task.prediction_level:
            panel = panel.loc[member_rows(bars).index].copy()
            panel["y"] = open_to_open_returns(bars, horizon=self.run.task.horizon).T.stack()
            if self.run.task.allocation_rules:
                from ..evaluation.portfolio.allocation import allocation_inputs
                holding_list, rankings = allocation_inputs(self.run.task, bars)
                if holding_list is not None:
                    panel["required_holding"] = holding_list.T.stack()
                if rankings is not None:
                    panel["rank"] = rankings.T.stack()
        self.temp = tempfile.TemporaryDirectory(dir="/dev/shm", prefix="qb-train-")
        data = Path(self.temp.name) / "train.csv"
        try:
            if self.run.task.prediction_level:
                panel.to_csv(data, chunksize=4096)
            else:
                panel.reset_index().sort_values(["date","symbol"]).to_csv(data,index=False)
            data.chmod(0o444)
            mounts = [(data, f"/data/train/{filename}")]
            if self.run.task.end_to_end_level == "easy":
                template = (Path(__file__).parents[1] / "templates" / "end_to_end_template.py")
                mounts.extend([(template, "/data/baseline/train.py"),
                               (template.with_name("ridge_template.py"), "/data/baseline/ridge.py")])
            if self.run.task.prediction_level == "easy":
                mounts.append(((Path(__file__).parents[1] / "templates" / "ridge_template.py"), "/data/baseline/train.py"))
            if self.run.task.baseline:
                files = {"strategy.py": self.run.task.baseline, "training.log": self.run.task.public_log}
                if self.run.task.baseline_features:
                    files["features.py"] = self.run.task.baseline_features
                for file, content in files.items():
                    path = data.parent / file
                    path.write_text(content)
                    path.chmod(0o444)
                    mounts.append((path, "/data/baseline/" + file))
            self.mounts = mounts  # Training inputs shared with GPU jobs.
            if self.run.task.kind == "end_to_end":
                reports = self.run.report.path / TRIAL_REPORTS
                reports.mkdir(parents=True, exist_ok=True)
                reports.chmod(0o755)
                mounts = [*mounts, (reports, f"/{TRIAL_REPORTS}")]
            self.scope = container(self.image, self.remaining() + getattr(self.run, "queue_cap", 0), mounts)
            self.name = self.scope.__enter__()
            self.run.report.event("research_environment", image=self.image, cpus=1, memory_mib=2048,
                                  work_mib=128, timeout_seconds=self.run.task.timeout_seconds)
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.name is not None:
                self.scope.__exit__(None,None,None)
        finally:
            self.name = None
            if self.temp:
                self.temp.cleanup()
                self.temp = None

    def execute(self, source):
        if self.python_calls >= self.run.task.max_python_calls:
            raise CandidateError(PYTHON_BUDGET_EXHAUSTED)
        if not isinstance(source,str) or not 0 < len(source.encode()) <= 32768:
            raise CandidateError("provide Python source up to 32 KiB")
        block = f"# --- run_python | call={self.run.call_count} ---\n{source}\n\n"
        path = self.run.report.path / "python.log"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as log:
            log.write(block)
        self.run.report.notify("python_source", block=block)
        if self.name is None:
            self.run.report.notify("research_setup")
        self.start()
        self.run.report.notify("research_start", tool="run_python")
        remaining = self.remaining()
        cap = self.run.task.python_call_timeout_seconds
        seconds = min(remaining, cap) if cap is not None else remaining
        # GNU timeout terminates the command group inside Docker. The host watchdog
        # allows one second for SIGKILL and one for the Docker client to return.
        duration = f"{max(0.000001, seconds):.6f}".rstrip("0").rstrip(".")
        cmd = ["docker", "exec", "-i", self.name, "timeout", "-k", "1", duration, "python", "-"]
        self.python_calls += 1
        started = time.monotonic()
        try:
            code, output, cut = asyncio.run(capture(cmd, source.encode(), seconds + 2, 8192))
            timed_out = code in (124, 137) and time.monotonic() - started >= seconds
        except TimeoutError:
            # The host watchdog expired before the Docker client returned.
            code, output, cut, timed_out = 124, b"", False, True
        result = {"exit_code":code, "output":output.decode(errors="replace"), "truncated":cut}
        error = {}
        if timed_out:
            result.update(timed_out=True, timeout_seconds=seconds)
            result["output"] += (f"\nrun_python timed out after {duration}s. This call counted. "
                                 "Check remaining_seconds, reduce the workload or vectorize, "
                                 "and reserve time for submit_final.")
            error.update(error_type="TimeoutError", timeout_seconds=seconds)
        elif code:
            # Keep the exception class for retry analysis without persisting arbitrary output.
            match = re.search(r"^(ValueError|TypeError|KeyError|RuntimeError|IndexError|SyntaxError|"
                              r"NameError|ModuleNotFoundError|FileNotFoundError|MemoryError|"
                              r"AttributeError|ImportError|AssertionError|PermissionError)\b",
                              result["output"], re.MULTILINE)
            if match:
                error["error_type"] = match.group(1)
        self.run.report.event("experiment", source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                              exit_code=code, truncated=cut, **error)
        return result

    def snapshot(self, bundle_dir, dest, required=("predict.py",)):
        if not isinstance(bundle_dir,str) or not bundle_dir or len(bundle_dir)>512:
            raise CandidateError("invalid bundle directory")
        path = PurePosixPath(bundle_dir)
        if path.is_absolute() or ".." in path.parts:
            raise CandidateError("bundle_dir must be relative to /work")
        self.start()
        # Resolve the path inside the container; never resolve an agent path on the host.
        export = ("import pathlib,sys,os; p=pathlib.Path(sys.argv[1]).resolve(strict=True); "
                  "assert p.is_relative_to('/work') and p.is_dir(); "
                  "os.execvp('tar',['tar','-C',str(p),'-cf','-','.'])")
        code, raw, cut = asyncio.run(capture(["docker","exec",self.name,"python","-I","-c",export,str(path)],
                                              b"",min(self.remaining(),30),MAX_BUNDLE+(2<<20)))
        if code or cut:
            raise CandidateError("cannot snapshot bundle; check directory and 32 MiB size limit")
        try:
            digest = extract_snapshot(raw, dest, required)
            for entry in required:
                if entry.endswith(".py"):
                    check = ["docker", "exec", "-i", self.name, "python", "-I", "-c",
                             "import sys; compile(sys.stdin.buffer.read(), sys.argv[1], 'exec')", entry]
                    code, _, _ = asyncio.run(capture(check, (dest / entry).read_bytes(), min(self.remaining(), 10), 2048))
                    if code:
                        raise CandidateError(f"invalid {entry}")
            return digest
        except (tarfile.TarError, FileExistsError, NotADirectoryError, IsADirectoryError) as exc:
            raise CandidateError("invalid bundle archive") from exc
