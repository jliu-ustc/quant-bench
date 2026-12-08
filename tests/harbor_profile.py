"""Check one YAML-only MCP profile through CLI, Harbor and offline replay."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from quant_bench.harbor import ROOT, load_json
from quant_bench.harbor.replay import compare_metrics
from quant_bench.run_config import snapshot_setting, config_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    args = parser.parse_args()
    if Path(args.job).name != args.job or args.job in ("", ".", ".."):
        parser.error("use a new job name")
    folder = ROOT / "runs" / args.job
    folder.mkdir(mode=0o700)
    source = Path(os.getenv("QUANT_BENCH_CONFIG") or ROOT/"run.yaml").resolve()
    snap, value = snapshot_setting(yaml.safe_load(source.read_text()), "cn")
    snapshot = Path(snap).resolve() if snap else config_path(source.parent, value)
    script = folder / "sample agent.py"
    shutil.copyfile(ROOT/"tests/harbor_external.py", script)
    name = "research_client_7"
    profile = {"type": "external", "command": [sys.executable, "./sample agent.py", "--check-profile"],
               "model": "offline-model", "api_key": "${PRIVATE_FIXTURE_KEY}",
               "base_url": "http://127.0.0.1:1/v1", "max_tokens": 16384,
               "env": {"CUSTOM_FLAG": "sent by config"}}
    config = folder/"run.yaml"
    config.write_text(yaml.safe_dump({
        "harness": name, "backtest": "fixed", "task": str(ROOT/"examples/factor/cn_daily_001.yaml"),
        "runs_dir": "local", "snapshots": {"cn": str(snapshot)},
        "harnesses": {name: profile, "other": {"type": "pi", "api_key": "${UNUSED_KEY}"}},
    }))
    env = dict(os.environ, PRIVATE_FIXTURE_KEY="offline-secret-761", UNRELATED_SECRET="not-shared-392",
               QUANT_BENCH_CONFIG=str(config), QB_PYTHON=sys.executable)
    for key in ("QUANT_BENCH_AGENT", "QUANT_BENCH_MODEL", "QUANT_BENCH_TASK", "QUANT_BENCH_RUNS_DIR"):
        env.pop(key, None)

    def run(*argv):
        subprocess.run(argv, env=env, cwd=ROOT, check=True, timeout=420)

    run(str(ROOT/"run.sh"), name, "--check-config")
    run(str(ROOT/"run.sh"), name)
    local, = (folder/"local").glob("*/result.json")
    scored = load_json(local)
    assert (scored["harness"], scored["status"]) == (name, "scored")
    jobs = folder/"jobs"
    run(sys.executable, "-m", "quant_bench.cli", "harbor", "run", name,
        "--jobs-dir", str(jobs), "--job-name", "live")
    original, = (jobs/"live").glob("*/verifier/result.json")
    result = load_json(original)
    assert result["status"] == "scored" and result["execution"]["harness"] == name
    compare_metrics(scored["metrics"], result["metrics"])
    frozen, = (original.parents[1]/"quantbench/runs").glob("*/result.json")
    assert load_json(frozen)["sha256"] == scored["sha256"]
    env.pop("PRIVATE_FIXTURE_KEY")
    env.pop("QUANT_BENCH_CONFIG")
    run(sys.executable, "-m", "quant_bench.harbor.replay", str(jobs/"live.json"), str(frozen.parent),
        "--job-name", "repeat", "--model", profile["model"], "--reference", str(original))
    assert len(load_json(jobs/"repeat/parity.json")) == 1
    for path in folder.rglob("*"):
        if path.is_file() and path != script and path.suffix in (".json", ".jsonl", ".log", ".txt"):
            assert b"offline-secret-761" not in path.read_bytes(), path
    print("PASS: YAML-only agent, local/Harbor scores identical, offline replay and secret checks")


if __name__ == "__main__":
    main()
