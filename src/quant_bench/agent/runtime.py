"""Agent launch adapters, isolated /dev/shm session setup, and process supervision."""
import asyncio
from contextlib import contextmanager
import json
import os
import shlex
import shutil
import sys
import tempfile
import time
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent


def executable(value):
    path = shutil.which(value)
    if not path:
        raise FileNotFoundError(f"Agent executable '{value}' was not found. Configure its binary or PATH.")
    return os.path.abspath(path)


def pi_extension(root, relay, *, dataelf_receipt=False):
    extension = root / "quant-tools.ts"
    settings = {"client":[sys.executable, str(HERE / "pi_client.py"), *relay],
                "dialogue":str(root / "dialogue.jsonl"), "dataelf": dataelf_receipt}
    extension.write_text("import install from " + json.dumps(str(HERE / "tools.ts")) + ";\n"
                         + "export default (pi:any) => install(pi, " + json.dumps(settings) + ");\n")
    return ["--no-builtin-tools", "--extension", str(extension)]


def pi(env, root, relay, names, prompt, options):
    binary = executable(env.get("QUANT_BENCH_PI_BIN") or env.get("DATAELF_PI_BINARY") or "pi")
    args = [binary, "--mode", "json", "--no-session", "--no-extensions", "--no-skills",
            "--no-prompt-templates", "--no-themes", *pi_extension(root, relay)]
    model = options.model or env.get("QUANT_BENCH_PI_MODEL")
    if model:
        args += ["--model", model]
    return [*args, "-p", prompt]


def dataelf(env, root, relay, names, prompt, options):
    extension = pi_extension(root, relay, dataelf_receipt=True)
    env.update(DATAELF_WORKSPACE=str(root/"runtime"), DATAELF_WORKSPACES_DIR=str(root/"jobs"),
               DATAELF_SQLITE_PATH=str(root/"runtime.sqlite"), DATAELF_ENABLE_SQLITE="0",
               DATAELF_PI_TIMEOUT_SECONDS=str(options.timeout_ms // 1000),
               DATAELF_PI_LOG_MODE="summary", DATAELF_PI_EXTRA_ARGS=shlex.join(extension))
    if options.model:
        env["DATAELF_PI_MODEL"] = options.model
    return [executable(options.dataelf), "run", "--domain", "finance", "--param",
            'finance_tools={"sql":false,"python":false,"web":false,"prices":false,"edgar":false}',
            "--param", "finance_extra_tools=" + json.dumps(names), prompt]


def deepseekharness(env, root, relay, names, prompt, options):
    binary = executable(env.get("QUANT_BENCH_DSH_BIN") or "dsh")
    env["DSH_HOME"] = str(root / "dsh-home")
    # Never load another session's transcripts, workspace instructions, or personal plugins.
    patches = [{"id": key, "disabled": True} for key in
               ("agent-instructions", "skill-filesystem", "session-log-deepseek", "session-telemetry-otel")]
    model = options.model or env.get("QUANT_BENCH_DSH_MODEL")
    if model:
        patches.append({"id":"agent-default-model", "config":{"provider":"deepseek-official", "model":model}})
    # The MCP client counts its server heading as part of the UTF-8 instruction payload.
    instruction_bytes = len(("### MCP server: bench\n\n" + prompt).encode("utf-8"))
    patches.append({"insert": [
        {"id":"quant-mcp", "name":"@deepseek-ai/dsh-mcp-client",
         "config":{"serverName":"bench", "transport":"stdio", "command":sys.executable, "args":relay,
                   "maxInstructionBytes":max(32768, instruction_bytes),
                   "startupTimeoutMs":30000, "failOnStartupError":True, "reconnect":{"enabled":False},
                   "toolCallTimeoutMs":max(120000, options.timeout_ms)}},
        {"id":"quant-tools", "name":str(HERE/"dsh_scope.mjs"),
         "config":{"names":["mcp__bench__" + name for name in names]}}]})
    patch = root / "bench.patch.yml"
    patch.write_text(yaml.safe_dump(patches, sort_keys=False))
    return [binary, "--profile", "headless", "--patch", str(patch), "--json", prompt]


ADAPTERS = {factory.__name__: factory for factory in (dataelf, pi, deepseekharness)}


@contextmanager
def prepared_agent(run, options, skill_file=None):
    # Harbor imports the supervisor in its own interpreter; the evaluator owns the MCP session.
    from quant_bench.data.online import child_env
    from quant_bench.research.connection import local_session
    from quant_bench.research.gateway.mcp_server import build_server
    from quant_bench.run_config import prepare_pi_profile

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


EXIT_GRACE_SECONDS = 5.0
GRACE_EXPIRED = "stopped_after_freeze"


def record_grace_stop(run):
    # The answer is already immutable. Keep supervisor cleanup out of error metrics.
    run.report.event("agent_stopped_after_freeze", grace_seconds=EXIT_GRACE_SECONDS)
    return "completed"


async def wait_for_agent(proc, control, remaining):
    """Race exit against the trusted session's deadline and freeze notices.

    The caller owns process-group cleanup, also on cancellation. Both ends of
    the pipe use the same host's monotonic clock, so IPC latency costs no extra time.
    """
    exited = asyncio.create_task(proc.wait())
    frozen = asyncio.create_task(control.readline())
    try:
        deadline = time.monotonic() + remaining
        while True:
            done, _ = await asyncio.wait((exited, frozen), timeout=max(0., deadline-time.monotonic()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                return "timeout"
            if exited in done:
                break
            notice = frozen.result()
            if not notice:
                raise RuntimeError("MCP session closed before the agent exited")
            event = json.loads(notice)
            if "deadline" in event:
                deadline = event["deadline"]
                frozen = asyncio.create_task(control.readline())
                continue
            deadline = event["frozen_at"] + EXIT_GRACE_SECONDS
            done, _ = await asyncio.wait((exited,), timeout=max(0., deadline - time.monotonic()))
            if not done:
                return GRACE_EXPIRED
            break
        code = exited.result()
        return "completed" if code == 0 else f"agent_exit_{code}"
    finally:
        for task in (exited, frozen):
            if not task.done():
                task.cancel()
        await asyncio.gather(exited, frozen, return_exceptions=True)
