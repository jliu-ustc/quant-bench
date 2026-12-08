"""Prepare private, snapshot-bound panels for deterministic controls only."""
import argparse
import json
from pathlib import Path
import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session, member_rows
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.forecast import rules_digest
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.walk_forward import expand


def prepare(root, market, store):
    for task in expand(Task.load(f"tasks/prediction/{market}_1d_easy.yaml")):
        directory = root / f"{market}{task.walk_forward_fold}"
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory/"panel.json"
        spec = dict(task=task.id, rules=rules_digest(task), snapshot=store.snapshot_sha256,
                    train=str(task.train), test=str(task.test))
        if marker.exists():
            if json.loads(marker.read_text()) != spec:
                raise ValueError("incompatible prediction cache, use a new output directory")
            continue
        session = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
        bars = session.history("test")
        features = session.prediction_features("test").loc[member_rows(bars).index]
        assert features.shape[1] == 164
        features.to_parquet(directory/"features.parquet")
        for stage in ("train","validation","test"):
            for horizon in (1,5):
                y = open_to_open_returns(bars,getattr(task,stage),horizon=horizon)
                y.to_parquet(directory/f"{stage}{horizon}.parquet")
        marker.write_text(json.dumps(spec))
        print(task.id, features.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("market", choices=("cn","us"))
    ap.add_argument("--config", type=Path, default=Path("run.yaml"))
    args = ap.parse_args()
    snapshot = args.config.resolve().parent/yaml.safe_load(args.config.read_text())["snapshots"][args.market]
    with LocalSnapshotStore(snapshot) as store:
        prepare(args.root.resolve(), args.market, store)
