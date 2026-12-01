"""Launch configurations only. Each executable drives its own model and research loop."""
import json
import os
import shlex
import shutil
import sys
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
    patches.append({"insert": [
        {"id":"quant-mcp", "name":"@deepseek-ai/dsh-mcp-client",
         "config":{"serverName":"bench", "transport":"stdio", "command":sys.executable, "args":relay,
                   "startupTimeoutMs":30000, "failOnStartupError":True, "reconnect":{"enabled":False},
                   "toolCallTimeoutMs":max(120000, options.timeout_ms)}},
        {"id":"quant-tools", "name":str(HERE/"dsh_scope.mjs"),
         "config":{"names":["mcp__bench__" + name for name in names]}}]})
    patch = root / "bench.patch.yml"
    patch.write_text(yaml.safe_dump(patches, sort_keys=False))
    return [binary, "--profile", "headless", "--patch", str(patch), "--json", prompt]


ADAPTERS = {factory.__name__: factory for factory in (dataelf, pi, deepseekharness)}
