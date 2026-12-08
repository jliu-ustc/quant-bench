"""Exercise the real Harbor/MCP/hidden grading path without a model service."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from quant_bench.agent.supervision import EXIT_GRACE_SECONDS
from quant_bench.harbor import ROOT, load_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", help="new name under runs/")
    args = parser.parse_args()
    folder = ROOT / "runs" / args.job
    if not args.job or Path(args.job).name != args.job or folder.exists():
        parser.error("use a new job name without path components")
    command = [os.environ.get("QB_PYTHON", sys.executable), str(ROOT / "tests/harbor_external.py")]
    variants = {"normal": [], "linger": ["--linger-after-freeze"],
                "empty": ["--no-submission"], "early-error": ["--exit-after-freeze"]}
    matrix = load_json(ROOT / "harbor/harbor-matrix.json")
    matrix["agents"] = [
        dict(import_path="quant_bench.harbor.agents:External", model_name=name,
             skip_model_parsing=True, kwargs={"command": command + flags})
        for name, flags in variants.items()
    ]
    matrix["tasks"] = [{"path": "harbor/tasks/factor_cn_daily_001"}]
    matrix["jobs_dir"] = str(folder.parent)
    folder.parent.mkdir(exist_ok=True)
    config = folder.with_suffix(".json")
    with config.open("x") as stream:
        json.dump(matrix, stream)
    subprocess.run(["harbor", "run", "-c", str(config), "--job-name", args.job],
                   cwd=ROOT, check=True)
    seen, scores = set(), set()
    for path in folder.glob("*/verifier/result.json"):
        result = load_json(path)
        name = result["execution"]["model"]
        assert name in variants and name not in seen, name
        seen.add(name)
        run, = (path.parents[1] / "quantbench/runs").glob("*/result.json")
        frozen = load_json(run)
        events = list(map(json.loads, run.with_name("events.jsonl").read_text().splitlines()))
        stops = [e for e in events if e["event"] == "agent_stopped_after_freeze"]
        assert len(stops) == int(name == "linger"), (name, stops)
        if name == "empty":
            assert result["status"] == "no_submission" and not frozen["submitted"], result["status"]
        else:
            assert result["status"] == result["scoring_status"] == "scored"
            assert frozen["status"] == "frozen" and frozen["submitted"]
            assert frozen["agent"] == ("agent_exit_7" if name == "early-error" else "completed")
            scores.add(load_json(path.with_name("reward.json"))["score"])
        if stops:
            submitted, = [e for e in events if e["event"] == "frozen"]
            elapsed = stops[0]["time"] - submitted["time"]
            assert EXIT_GRACE_SECONDS - .05 <= elapsed < EXIT_GRACE_SECONDS + 3, elapsed
            print(f"Frozen to process-group cleanup: {elapsed:.3f}s")
        print(name, frozen["agent"], result["status"])
    assert seen == set(variants) and len(scores) == 1, (seen, scores)
    print("PASS: identical hidden scores", scores)


if __name__ == "__main__":
    main()
