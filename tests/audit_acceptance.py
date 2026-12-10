"""Operator-only deterministic fixtures. Never expose these to an agent."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation import score_submission
from quant_bench.run_config import resource_root
from quant_bench.harbor import load_json
ROOT = resource_root()
from quant_bench.research.protocol import instructions
from quant_bench.run_config import snapshot_setting, config_path
import yaml


def tasks():
    return [Task.load(p) for p in sorted((ROOT / "Legacy/tasks/diagnosis").glob("*/task.yaml"))]


def witness(task):
    if task.diagnosis_rules.difficulty == "hard":
        from quant_bench.evaluation.diagnosis.scenarios import example
        return example(task.market, trigger=True)
    return {
        "closes": {"AAA": [10,10,10,10,10,12,11,12], "BBB": [10,10,10,10,12,30,22,21],
                   "CCC": [11,11,11,12,15,22,23,21], "DDD": [16,15,14,13,12,11,10,9]},
        "weights": {"AAA": .4, "BBB": 0., "CCC": 0., "DDD": .4}, "cutoff": 5
    }


def fixture(task, bank):
    spec = task.diagnosis_rules
    files = {"diagnosis.json": json.dumps({"verdict": spec.truth})}
    if spec.truth != "clean":
        ref, = [t for t in bank if t.diagnosis_rules.rule == spec.rule and t.diagnosis_rules.truth == "clean"]
        files.update({"features.py":ref.baseline_features, "strategy.py":ref.baseline,
                      "witness.json":json.dumps(witness(task))})
    return files


def exercise(task, bank, session, image):
    spec = task.diagnosis_rules
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        for name, text in fixture(task, bank).items():
            p = root / name
            p.write_text(text)
            p.chmod(0o444)
        public = score_submission(task, session, root, image, "validation")
        assert set(public) <= {"format_ok", "legal", "public_weights"} and public.get("legal", True), public
        official = score_submission(task, session, root, image, "test")
        assert official["audit_score"] == 100, (task.id, official)
        print(task.id, spec.difficulty, spec.truth, official, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("level", choices=("easy", "medium", "hard"))
    p.add_argument("--image", default="quant-bench-research:2")
    args = p.parse_args()
    bank = tasks()
    selected = [t for t in bank if t.diagnosis_rules.difficulty == args.level]
    assert len(selected)==6
    config = yaml.safe_load((ROOT/"run.yaml").read_text())
    for market in ("cn", "us"):
        group = [t for t in selected if t.market == market]
        assert Counter(t.diagnosis_rules.truth for t in group) == {"logic":1, "leakage":1, "clean":1}
        assert len({instructions(t).replace(t.id,"id") for t in group}) == 1
        env, configured = snapshot_setting(config, market)
        with LocalSnapshotStore(env or config_path(ROOT, configured)) as store:
            session = Session(group[0], None, lambda *a, **k: None, snapshot_store=store)
            for task in group:
                exercise(task, bank, session, args.image)
    print("PASS", args.level, len(selected))


if __name__ == "__main__":
    main()
