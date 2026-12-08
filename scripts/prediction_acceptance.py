"""Exercise the real daily Docker scorer. Cache only fixed, causal per-symbol features on the operator side."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session, member_rows
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.forecast import train_table, rules_digest
from quant_bench.evaluation.prediction import score_bundle
from quant_bench.research import ridge_template
from quant_bench.walk_forward import expand
from quant_bench.harbor import store_json


def check(root, m, number, store, selected, image):
    task = expand(Task.load(f"tasks/prediction/{m}_1d_easy.yaml"))[number-1]
    folder = root / f"{m}{number}"
    folder.mkdir(parents=True, exist_ok=True)
    # Cache is private to one market/snapshot/fold. Hard filtering occurs before any data leave the host.
    source = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
    panel = source.history("test")
    key = f"{store.snapshot_sha256}-{task.feature_library.digest}-{task.train[0]}-{task.test[1]}"
    cache = folder / f"{key}.parquet"
    if (folder/"panel.json").is_file():
        marker = json.loads((folder/"panel.json").read_text())
        if marker["snapshot"] != store.snapshot_sha256 or marker["rules"] != rules_digest(task):
            raise ValueError("prediction cache is stale")
        cache = folder/"features.parquet"
    if not cache.exists():
        features = source.prediction_features("test").loc[member_rows(panel).index]
        features.to_parquet(cache)
        del features
    del source, panel
    gc.collect()
    full = pd.read_parquet(cache)
    assert len(full.columns) == 164
    for h in (1, 5):
        for level in ("easy", "medium", "hard"):
            t = expand(Task.load(f"tasks/prediction/{m}_{h}d_{level}.yaml"))[number-1]
            out = folder / t.id
            out.mkdir(exist_ok=True)
            if (out/"result.json").exists():
                prior = json.loads((out/"result.json").read_text())
                if prior["rules_sha256"] != rules_digest(t) or prior["snapshot_sha256"] != store.snapshot_sha256:
                    raise ValueError("frozen acceptance result is stale")
                continue
            if selected and level != selected:
                continue
            then = time.monotonic()
            ses = Session(t, None, lambda *a, **kw: None, snapshot_store=store)
            for stage in ("train", "test"):
                idx = member_rows(ses.history(stage)).index
                ses.feature_panels[stage] = full.loc[idx]
            df = train_table(ses)
            fit = ridge_template.fit(df.iloc[i:i+8192] for i in range(0, len(df), 8192))
            del df
            ses._forecast_ridge = fit
            bundle = out / "bundle"
            bundle.mkdir(exist_ok=True)
            (bundle/"predict.py").write_bytes(Path(ridge_template.__file__).read_bytes())
            np.savez(bundle/"model.npz", **fit)
            bundle.chmod(0o755)
            metrics = score_bundle(t, ses, bundle, image, "test", t.grading_seconds, output=out)
            assert abs(metrics["delta_rank_ic"]) < 1e-6, metrics
            row = dict(task_id=t.id, evaluator=t.evaluator_version,
                       snapshot_sha256=store.snapshot_sha256, rules_sha256=rules_digest(t),
                       metrics=metrics, seconds=time.monotonic()-then, primary_metric="rank_ic", status="scored")
            store_json(out / "result.json", row)
            print(t.id, metrics["rank_ic"], row["seconds"], flush=True)
            del ses
            gc.collect()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("market", choices=["cn","us"])
    ap.add_argument("--level")
    ap.add_argument("--config", type=Path, default=Path("run.yaml"))
    ap.add_argument("--image", default="quant-bench-research:2")
    args = ap.parse_args()
    path = args.config.resolve().parent / yaml.safe_load(args.config.read_text())["snapshots"][args.market]
    with LocalSnapshotStore(path) as store:
        for number in (1, 2, 3):
            check(args.root.resolve(), args.market, number, store, args.level, args.image)
