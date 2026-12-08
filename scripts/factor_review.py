"""Independent replay and export of accepted expressions. Never invoke a model."""
import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import yaml

from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.grading import grade_run, load_grading_task
from quant_bench.harbor import task_source, frozen_run, load_json, store_json
from quant_bench.harbor.replay import compare_metrics
from quant_bench.harbor.summary import summarize


def review(job, root, watch):
    config = yaml.safe_load(Path("run.yaml").read_text())
    with ExitStack() as stack:
        stores = {}
        reviewed, expressions = {}, {}
        while True:
            final = not watch or (job.parent/(job.name+".exit")).exists()
            summary = summarize(job)
            for row in summary["trials"]:
                task_id = row["task_id"]
                if row["status"] != "scored" or task_id in reviewed:
                    continue
                trial = job/row["trial"]
                raw = load_json(trial/"verifier/result.json")
                frozen = frozen_run(trial, task_id)
                t = load_grading_task(task_source(task_id), frozen)
                m = t.market
                if m not in stores:
                    stores[m] = stack.enter_context(LocalSnapshotStore(Path(config["snapshots"][m])))
                out = root/"replay"/task_id
                result = grade_run(t, frozen, out, None, snapshot_store=stores[m])
                assert result["status"] == "scored", result["status"]
                for key in ("sha256","snapshot_sha256","rules_sha256","primary_metric","evaluator"):
                    assert raw[key] == result[key], key
                compare_metrics(raw["metrics"], result["metrics"])
                expr = load_json(frozen/"submissions/final.json")["source"]
                expressions[task_id] = expr
                trials = []
                with (frozen/"events.jsonl").open() as f:
                    for line in f:
                        e = json.loads(line)
                        if e["event"] == "trial":
                            n = e["candidate"]
                            candidate = load_json(frozen/f"submissions/{n}.json")["source"]
                            trials.append(dict(candidate=n, same_expression=expr == candidate,
                                               status=e["status"], score=(e.get("metrics") or {}).get(t.primary_metric)))
                reviewed[task_id] = dict(
                    source=expr, trials=trials, primary_metric=t.primary_metric, metrics=result["metrics"],
                    sha256=result["sha256"], snapshot=result["snapshot_sha256"], rules=result["rules_sha256"],
                    usage=raw.get("usage"), python_calls=raw.get("python_calls"), replayed=True,
                    trial_count=raw.get("trial_count"), seconds=row["agent_seconds"])
                print(task_id, "replayed", raw["metrics"][t.primary_metric], flush=True)
                store_json(root/"expressions.json", expressions)
                store_json(root/"reviewed.json", reviewed)
            if final:
                store_json(root/"summary.json", summary)
                print("final", summary["statuses"], flush=True)
                break
            time.sleep(15)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    review(args.job, args.job.parent, args.watch)
