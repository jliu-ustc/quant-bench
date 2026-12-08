"""Exercise four exit paths against the real Harbor supervisor and verifier."""
import json
from pathlib import Path
import sys

from harbor_profile import arguments, run_profiles
from quant_bench.agent.supervision import EXIT_GRACE_SECONDS
from quant_bench.harbor import load_json


def main():
    args = arguments(__doc__)
    variants = {"submitted":[], "linger":["--linger-after-freeze"], "early-error":["--exit-after-freeze"],
                "empty":["--no-submission"]}
    command = [sys.executable,str(Path(__file__).with_name("harbor_external.py").resolve())]
    profiles = {k:dict(type="external", command=command+flags) for k,flags in variants.items()}
    experiment = run_profiles(args.config,args.output,profiles)
    seen, scores = set(), set()
    for path in (experiment/"group-001").glob("*/verifier/result.json"):
        result = load_json(path)
        name = result["execution"]["harness"]
        assert name in variants and name not in seen
        seen.add(name)
        if name == "empty":
            assert result["status"] == "no_submission"
        else:
            assert result["status"] == "scored"
            scores.add(result["metrics"][result["primary_metric"]])
        trace, = (path.parents[1]/"quantbench/runs").glob("*/events.jsonl")
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        stops = [e for e in events if e["event"] == "agent_stopped_after_freeze"]
        assert len(stops) == int(name=="linger")
        if stops:
            frozen, = [e for e in events if e["event"]=="frozen"]
            assert EXIT_GRACE_SECONDS - .05 <= stops[0]["time"]-frozen["time"] < EXIT_GRACE_SECONDS+3
    assert seen == set(variants) and len(scores) == 1


if __name__ == "__main__":
    main()
