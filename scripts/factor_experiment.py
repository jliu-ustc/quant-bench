"""Fixed controls, validation-only search, and paired cross-scoring of frozen submissions."""
import argparse
import json
import random
from pathlib import Path

import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.mining import MiningStage, rules_digest


def baselines():
    seeds = json.loads(Path("src/quant_bench/factor_seeds.json").read_text())
    base = {r["name"]: r["source"] for r in seeds}
    rev = seeds[0]["source"]
    base.update(clone=f"2*({rev})", reverse=f"-({rev})",
                interaction="(1-$close/(Ref($close,3)+0.000001))*($volume/(Mean($volume,10)+1))")
    rng = random.Random(1207)
    for i in range(5):
        a, b = rng.sample(["$open", "$low", "$high", "$close"], 2)
        n, m = rng.sample([2,3,5,8,13,21,34], 2)
        base[f"random{i}"] = f"Mean({a},{n})/(Mean({b},{m})+0.000001)-1"
    for i, n in enumerate((1, 2, 3, 8, 15)):
        base[f"param{i}"] = f"1-$close/(Ref($close,{n})+0.000001)"
    # Five OHLCV expressions from Alpha158 expressible in our single-factor DSL.
    from qlib.contrib.data.loader import Alpha158DL
    sources, names = Alpha158DL.get_feature_config()
    for name in ("ROC5", "ROC10", "ROC20", "ROC30", "ROC60"):
        base[name] = sources[names.index(name)]
    return base


def evaluate(market, store, out, submissions):
    tasks = [Task.load(p) for p in sorted(Path("tasks/factor").glob(f"{market}_?d_*.yaml"))]
    session = Session(tasks[0], None, lambda *a, **kw: None, snapshot_store=store)
    refs = {r["source"] for t in tasks if t.reference_library for r in t.reference_library.members}
    table = {}
    pools = {"random5": "random", "reversal5": "param", "alpha158_roc5": "ROC"}
    controls = baselines() if submissions is None else submissions
    for stage in (["validation","test"] if submissions is None else ["test"]):
        panel = session.history(stage)
        values = {}
        def value(expr):
            if expr not in values:
                values[expr] = formula(expr, panel)
            return values[expr]
        for expr in sorted(refs):
            value(expr)
        print(market, stage, "reference panels ready", flush=True)
        for t in tasks:
            context = MiningStage(t, session, stage, computed=values)
            key = t.primary_metric
            record = table.setdefault(t.id, dict(metric=key, snapshot=store.snapshot_sha256,
                                                digest=rules_digest(t), selected={}))
            rows = record[stage] = {}
            for name, source in controls.items():
                if submissions is not None:
                    if not name.startswith(f"factor_{market}_{t.horizon}d_"):
                        continue
                elif any(name.startswith(p) for p in pools.values()):
                    if stage == "test" and name not in record["selected"].values():
                        continue
                elif stage == "validation":
                    continue
                result = context.score(value(source))
                rows[name] = dict(source=source, score=result[key], metrics=result)
            if stage == "validation":
                for label, prefix in pools.items():
                    valid = [k for k,v in rows.items() if k.startswith(prefix) and v["score"] is not None]
                    record["selected"][label] = max(valid, key=lambda k: rows[k]["score"], default=None)
            elif submissions is None and t.reference_library:
                for name in list(controls)[:8]:
                    item = rows[name]
                    if t.mining_rules.rule == "rank-mining-v2":
                        assert item["score"] is None and item["metrics"]["eligibility"] == "ineligible", (t.id, name)
                        assert item["metrics"]["residual_variance_ratio"] < t.mining_rules.min_residual_variance_ratio
                    else:
                        assert abs(item["score"]) < 1e-9, (t.id, name)
            out.write_text(json.dumps(table, allow_nan=False, indent=2))
            print(t.id, stage, {k: round(v["score"],6) if v["score"] is not None else None for k,v in rows.items()}, flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["search"]:
        from factor_search import main
        del sys.argv[1]
        raise SystemExit(main())
    parser = argparse.ArgumentParser()
    parser.add_argument("market", choices=["cn","us"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--submissions", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(Path("run.yaml").read_text())
    with LocalSnapshotStore(Path(config["snapshots"][args.market])) as store:
        evaluate(args.market, store, args.output,
                 json.loads(args.submissions.read_text()) if args.submissions else None)
