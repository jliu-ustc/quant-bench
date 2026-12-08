"""Compare a pinned pre-refactor answer with first grading and a same-trial retry.

Run as a module against an operator-owned experiment prepared from the task matrix.
The reference directory for each task contains its submission and reference.json.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil

import pandas as pd

from quant_bench.grading import grade_trial
from quant_bench.harbor import store_json, load_json
from quant_bench.research.runtime import bundle_digest


def compare(left, right, key="metrics"):
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(f"{key}: fields differ: {left.keys() ^ right.keys()}")
        for name in left:
            compare(left[name], right[name], f"{key}.{name}")
    elif isinstance(left, list):
        if len(left) != len(right):
            raise AssertionError(f"{key}: different lengths")
        for i, (a, b) in enumerate(zip(left,right)):
            compare(a,b,f"{key}[{i}]")
    elif type(left) is float and type(right) in (float,int):
        if not math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-12):
            raise AssertionError(f"{key}: {left} != {right}")
    elif left != right:
        raise AssertionError(f"{key}: {left!r} != {right!r}")


def verify(experiment, group, reference, task_id):
    original = reference / task_id
    expected = load_json(original/"reference.json")
    trial = experiment / group / task_id
    trial.mkdir(parents=True, exist_ok=True)
    answer = trial / "submission"
    if not answer.exists():
        shutil.copytree(original/"submission",answer)
    digest = bundle_digest(answer)
    assert digest == bundle_digest(original/"submission")
    metadata = trial / "quantbench"
    metadata.mkdir(exist_ok=True)
    store_json(metadata/"execution.json",dict(submission_sha256=digest, image=expected.get("image"), harness="fixed"))
    store_json(trial/"config.json",dict(task={"path":str(experiment/"packages"/group/task_id)},
                                        agent={"kwargs":{"profile":"fixed"}}))
    result_dir = trial / "verifier"
    for attempt in ("first","retry"):
        result = grade_trial(trial,refresh_summary=False)
        for name in ("task_id","evaluator","primary_metric","status","scoring_status","snapshot_sha256","metrics"):
            if name not in result:
                raise AssertionError(f"{task_id}: {result.get('status')} {result.get('error')}")
            compare(expected[name],result[name],name)
        old_dirs = list((original/"old").glob("*/events.jsonl"))
        for artifact in ("signals.parquet","factors.parquet","trades.parquet","nav.parquet","allocation-risk.parquet"):
            if not old_dirs:
                continue
            old = old_dirs[-1].parent / artifact
            new = result_dir / artifact
            if old.exists() != new.exists():
                raise AssertionError(f"{task_id}: missing {artifact}")
            if old.exists():
                pd.testing.assert_frame_equal(pd.read_parquet(old),pd.read_parquet(new),rtol=1e-10,atol=1e-12)
        store_json(trial/(attempt+".json"),dict(status=result["status"], answer=digest,
                rules=result["rules_sha256"], market=result["snapshot_sha256"],score=result["metrics"].get(result["primary_metric"])))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("group")
    parser.add_argument("task_id")
    args=parser.parse_args()
    trial = args.experiment / args.group / args.task_id
    trial.mkdir(parents=True, exist_ok=True)
    with (trial / ".acceptance.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = trial / "retry.json"
        if marker.exists():
            # Confirm the inputs still match the completed result before resuming the matrix.
            from quant_bench.harbor.matrix import inputs
            from quant_bench.grading import evaluator_digest
            task, market, _ = inputs(trial)
            saved = load_json(marker)
            assert saved["rules"] == evaluator_digest(task) and saved["market"] == market["sha256"]
            assert saved["answer"] == bundle_digest(args.reference / args.task_id / "submission") == bundle_digest(trial / "submission")
        else:
            verify(args.experiment, args.group, args.reference, args.task_id)
