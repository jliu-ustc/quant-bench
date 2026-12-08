"""Summarize complete controls without counting the identical Easy/Medium ridge twice."""
from pathlib import Path
import argparse
import csv
import json
from statistics import fmean

from quant_bench.walk_forward import aggregate


def write(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(root):
    runs,controls=[],[]
    folds = []
    for file in sorted(root.glob("??[123]/prediction_*/result.json")):
        item=json.loads(file.read_text())
        assert item["status"]=="scored"
        folds.append(item)
        m=item["metrics"]
        runs.append(dict(task=item["task_id"],seconds=item["seconds"],rank_ic=m["rank_ic"],
                         rank_icir=m["rank_icir"],positive_ic_rate=m["positive_ic_rate"],
                         mse=m["mse"],rmse_bps=m["rmse_bps"],valid_days=m["valid_days"],
                         delta_rank_ic=m["delta_rank_ic"],seen=m.get("seen",{}).get("rank_ic"),
                         gap=m.get("generalization_gap"),snapshot=item["snapshot_sha256"],rules=item.get("rules_sha256")))
    for file in sorted(root.glob("??[123]/controls-*-cpu.json")):
        item=json.loads(file.read_text())
        scores=item.pop("scores")
        item.pop("panel",None)
        for name,s in scores.items():
            controls.append(dict(**item,model=name,**s))
    assert len({row["task"] for row in runs})==36 and len(controls)==432
    write(root/"windows.csv",runs)
    write(root/"controls.csv",controls)
    tasks=[]
    for group in sorted(aggregate(folds), key=lambda g: g["task_id"]):
        q3, q4, q1 = group["quarters"]
        tasks.append(dict(task=group["task_id"], q3=q3, q4=q4, q1=q1, mean=group["score"]))
    write(root/"tasks.csv",tasks)
    summary=[]
    for name in sorted({r["model"] for r in controls}):
        for level in ("full","hard"):
            def scores(n):
                out={(r["market"],r["horizon"],r["fold"]):r["rank_ic"] for r in controls
                     if r["model"]==name and r["level"]==level and r["features"]==n}
                assert len(out)==12
                return out
            a,b=scores(158),scores(164)
            summary.append(dict(model=name,level=level,alpha158=fmean(a.values()),mixed=fmean(b.values()),
                                delta=fmean(b[k]-a[k] for k in a),wins=sum(b[k]>a[k] for k in a)))
    write(root/"ablation.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
