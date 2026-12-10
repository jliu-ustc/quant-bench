"""Verify a YAML-configured external MCP client and same-trial regrading."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import yaml

from quant_bench.harbor import load_json
from quant_bench.harbor.matrix import launch
from quant_bench.run_config import snapshot_setting


def run_profiles(config, output, profiles):
    source = config.resolve()
    cfg = yaml.safe_load(source.read_text())
    override, value = snapshot_setting(cfg, "cn")
    snapshot = Path(override).resolve() if override else (source.parent / value).resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = output / "run.yaml"
    run.write_text(yaml.safe_dump(dict(
        runs_dir=str(output.resolve()), snapshots={"cn":str(snapshot)},
        harnesses=profiles, matrix=[dict(tasks=["factor_large_cap_daily"], windows=[1], methods=list(profiles))])))
    return launch(run)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main():
    args = arguments(__doc__)
    profile = dict(type="external",command=[sys.executable,str(Path(__file__).with_name("harbor_external.py").resolve()),"--check-profile"],
                   model="offline-model",api_key="${PRIVATE_FIXTURE_KEY}",base_url="http://127.0.0.1:1/v1",
                   max_tokens=16384,env={"CUSTOM_FLAG":"sent by config"})
    with patch.dict(os.environ,PRIVATE_FIXTURE_KEY="offline-secret-761",UNRELATED_SECRET="not-shared-392"):
        exp = run_profiles(args.config,args.output,{"custom_client":profile})
    result, = (exp/"group-001").glob("*/verifier/result.json")
    first = load_json(result)
    assert first["status"] == "scored"
    trial = result.parents[1]
    subprocess.run([sys.executable,"-m","quant_bench.cli","grade","--trial",str(trial)],check=True)
    again = load_json(result)
    assert (first["sha256"],first["metrics"]) == (again["sha256"],again["metrics"])
    assert len(load_json(exp/"summary.json")["trials"]) == 1
    for path in exp.rglob("*"):
        if path.is_file() and path.suffix in (".json",".jsonl",".log",".txt"):
            assert b"offline-secret-761" not in path.read_bytes(), path


if __name__ == "__main__":
    main()
