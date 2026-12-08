"""Supervise one native harness while the evaluator owns its single MCP session."""
import asyncio
from contextlib import contextmanager, nullcontext
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from quant_bench.data.research_material import child_env
from quant_bench.research.connection import local_session
from quant_bench.research.gateway.mcp_server import build_server
from quant_bench.run_config import prepare_pi_profile
from .adapters import ADAPTERS
from .failure import terminal_reason, output_tail
from .supervision import EXIT_GRACE_SECONDS, record_grace_stop
from .dataelf import forward_dialogue, read_pi_log


def dsh_events(stream, report, totals):
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(position)
            return
        try:
            item = json.loads(line)
        except ValueError:
            continue
        kind = item.get("type")
        if kind == "status" and item.get("phase") == "step_end":
            totals.append(item.get("usage", {}).get("totalTokens"))
        elif kind == "text":
            report.notify("agent_io", kind="assistant", text=item["text"])
        elif kind in {"tool_call", "tool_result"}:
            field = "input" if kind == "tool_call" else "result"
            report.notify("agent_io", kind="call" if kind == "tool_call" else "result",
                          name=item.get("tool", "MCP"), id=item.get("callId", ""),
                          text=json.dumps(item.get(field), ensure_ascii=False))
        elif kind == "error":
            report.notify("agent_io", kind="interrupted", text=item.get("message", "Harness error"))


@contextmanager
def prepared_agent(run, options, skill_file=None):
    name = getattr(options, "adapter", options.agent)
    options.timeout_ms = (run.task.timeout_seconds + getattr(run, "queue_cap", 0)) * 1000
    server = build_server(run, skill_file=skill_file)
    tools = asyncio.run(server.list_tools())
    names = [tool.name for tool in tools]
    prompt = server.instructions
    env = child_env()
    for secret_key in list(env):
        if secret_key in {"QUANT_BENCH_SNAPSHOT_DIR", "QUANT_BENCH_DATA_MODE", "QUANT_BENCH_CONFIG", "QUANT_BENCH_RESEARCH_CORPUS", "QUANT_BENCH_RESEARCH_CACHE"} or secret_key.startswith("QB_SNAPSHOT_"):
            env.pop(secret_key, None)
    # Transient native transcripts can contain market data. Keep them off disk.
    mounts = Path("/proc/mounts").read_text().splitlines()
    if not any(row.split()[1:3] == ["/dev/shm", "tmpfs"] for row in mounts):
        raise RuntimeError("managed runs require tmpfs mounted at /dev/shm")
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="quant-bench-") as directory:
        root = Path(directory)
        prepare_pi_profile(getattr(options, "pi_gateway", None), root, env,
                           model_name=getattr(options, "model", None),
                           max_tokens=getattr(options, "pi_max_tokens", None),
                           context_window=getattr(options, "pi_context_window", None))
        workspace = root / "work"
        workspace.mkdir()
        with local_session(server, root) as relay:
            if name == "external":
                import sys
                env = {key: env[key] for key in ("PATH", "LANG", "HOME") if key in env}
                env.update(getattr(options, "external_env", {}))
                (root/"instruction.md").write_text(prompt, encoding="utf-8")
                env["QUANT_BENCH_MCP"] = json.dumps({"command": sys.executable, "args": relay})
                env["QUANT_BENCH_MODEL"] = options.model
                cmd = options.external_command
            else:
                cmd = ADAPTERS[name](env, root, relay, names, prompt, options)
            run.report.event("agent_launch", harness=options.agent, adapter=name)
            run.report.notify("agent_io", kind="user", text=prompt)
            run.report.notify("agent_io", kind="tools", text=json.dumps(
                [t.model_dump(by_alias=True, exclude_none=True) for t in tools], ensure_ascii=False))
            yield root, cmd, env, workspace


def execute(run, options, skill_file):
    name = getattr(options, "adapter", options.agent)
    with prepared_agent(run, options, skill_file) as (root, cmd, env, workspace):
        totals = []
        raw = root / "agent.log"
        dialogue = root / "dialogue.jsonl"
        dialogue.touch(mode=0o600)
        prompt = (root/"instruction.md").open("rb") if name == "external" else nullcontext(subprocess.DEVNULL)
        with prompt as stdin, raw.open("wb") as stdout, (root/"stderr").open("wb") as stderr, \
                dialogue.open("rb") as messages, raw.open("rb") as events:
            proc = subprocess.Popen(cmd, env=env, cwd=workspace, stdout=stdout, stderr=stderr,
                                    stdin=stdin, start_new_session=True)

            def collect():
                if name == "deepseekharness":
                    dsh_events(events, run.report, totals)
                elif name != "external":
                    forward_dialogue(messages, run.report)

            try:
                run.report.notify("started")
                while proc.poll() is None:
                    collect()
                    if run.missing or run.conflict:
                        status = "data_unavailable"
                        break
                    frozen_at = run.frozen_at
                    deadline = (frozen_at + EXIT_GRACE_SECONDS if frozen_at is not None
                                else getattr(run, "deadline", run.started + run.task.timeout_seconds))
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        status = record_grace_stop(run) if frozen_at is not None else "timeout"
                        break
                    time.sleep(min(.1, remaining))
                else:
                    status = "completed" if proc.returncode == 0 else f"agent_exit_{proc.returncode}"
            finally:
                # An adapter or model can exit ahead of its stdio helper.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                collect()
        run.report.notify("exited", code=proc.returncode)
        if name == "external":
            # Third-party stdout/stderr can contain arbitrary credentials or prompts.
            return status, None
        if status.startswith("agent_exit_") or (status == "completed" and run.final is None):
            stderr = output_tail(root / "stderr")
            reason = terminal_reason(name, raw, stderr, proc.returncode)
            if reason:
                run.record_agent_error(reason)
                if stderr and stderr != reason:
                    run.report.notify("agent_io", kind="interrupted", text=stderr)
        files = [raw] if name == "pi" else (root/"jobs").rglob("pi_events.jsonl")
        for path in files:
            totals.extend(read_pi_log(path, run.report))
        usage = sum(totals) if totals and all(type(n) is int and n >= 0 for n in totals) else None
        return status, usage
