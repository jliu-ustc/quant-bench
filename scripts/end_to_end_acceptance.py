"""Fit the mechanical candidate on authorized training rows and score its frozen three-part bundle."""
import argparse
import json
from pathlib import Path
import subprocess

import pandas as pd
import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import member_rows
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.end_to_end import inputs, reference, Utility
from quant_bench.evaluation import allocation_controls, portfolio
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.grading import grade_run
from quant_bench.research.end_to_end_template import build
from quant_bench.research.ridge_template import fit
from quant_bench.research.runtime import bundle_digest
from quant_bench.runner import Run
from quant_bench.walk_forward import expand


def accept(task,store,image,dest,replay):
    marker = dest/"completed.json"
    if marker.exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    run = Run(task,None,dest,snapshot_store=store)
    try:
        run.pin_market()
        panel = run.session.partition("train")
        rows = inputs(run.session,"train").loc[member_rows(panel).index].copy()
        labels = open_to_open_returns(panel,task.train,horizon=task.horizon)
        rows["y"] = labels.T.stack().reindex(rows.index)
        bundle = run.report.path/"submissions/0.bundle"
        build((rows.iloc[i:i+8192] for i in range(0,len(rows),8192)),bundle,fit)
        del rows
        run.session.feature_panels.pop("train",None)
        run.freeze_bundle(dict(candidate=0,bundle="submissions/0.bundle",sha256=bundle_digest(bundle),image=image))
        result = run.finish("completed")
        if result["status"] != "scored":
            raise RuntimeError(f"{run.report.path}: {result.get('error',result['status'])}")
        scores = result["metrics"]
        assert scores["portfolio_utility"] == scores["replays"]["candidate_candidate"]["portfolio_utility"]
        assert abs(scores["replays"]["candidate_reference"]["portfolio_utility"]-scores["portfolio_utility"]) < 1e-9
        assert abs(scores["replays"]["reference_candidate"]["portfolio_utility"]-
                   scores["replays"]["reference_reference"]["portfolio_utility"]) < 1e-9
        test = run.session.history("test")
        labels = open_to_open_returns(test,task.test,horizon=task.horizon)
        signals = pd.read_parquet(run.report.path/"signals.parquet").pivot(index="date",columns="symbol",values="pred_return")
        members = run.session.membership("test").loc[str(task.test[0]):str(task.test[1])]
        signals.index = signals.index.as_unit(members.index.unit)
        pd.testing.assert_frame_equal(signals.notna().reindex(columns=members.columns,fill_value=False),
                                      members.iloc[:-2],check_names=False,check_freq=False)
        trades = pd.read_parquet(run.report.path/"trades.parquet")
        tail = trades[(trades.date>labels.index[-1]) & ((trades.buy>0)|(trades.sell>0))]
        if task.horizon == 5:
            assert len(signals.loc[signals.index>labels.index[-1]]) == 4 and not tail.empty
        controls = {}
        if task.walk_forward_fold == 1 and task.market == "us" and task.horizon == 1:
            for method in ("cash","equal","alternate"):
                def decide(day,state,rules,pred):
                    if method == "alternate":
                        # Reverse the candidate ranking every second decision day.
                        sign = 1 if signals.index.get_loc(day)%2 == 0 else -1
                        pred = {s:sign*v for s,v in pred.items()}
                    return allocation_controls.allocate("rank" if method=="alternate" else method,
                                                        day,None,state,rules,pred)
                controls[method] = portfolio.score(None,test,task.test,task.portfolio,run.session.confirmed_open_halt,
                                                   signals=signals,strategy=decide,monitor=Utility())
            assert controls["cash"]["portfolio_utility"] == 0
        if replay:
            again = grade_run(task,run.report.path,dest/"replay",None,snapshot_store=store)
            assert again["metrics"] == scores
            for name in ("signals","nav","trades","factors"):
                pd.testing.assert_frame_equal(pd.read_parquet(run.report.path/(name+".parquet")),
                                              pd.read_parquet(dest/"replay"/(name+".parquet")),check_exact=True)
        marker.write_text(json.dumps(dict(task=task.id,run=str(run.report.path),metrics=scores,controls=controls,
                                          replay=replay,tail_fill_days=tail.date.nunique(),
                                          last_fill=str(tail.execution_date.max()) if len(tail) else None)))
        print(task.id,scores["portfolio_utility"],"tail fill days",tail.date.nunique(),flush=True)
    finally:
        run.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",type=Path)
    parser.add_argument("fold",type=int,choices=(1,2,3))
    parser.add_argument("out",type=Path)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--image",default="quant-bench-research:2")
    parser.add_argument("--replay",action="store_true")
    a = parser.parse_args()
    task = expand(Task.load(a.task))[a.fold-1]
    path = a.config.resolve().parent/yaml.safe_load(a.config.read_text())["snapshots"][task.market]
    image = subprocess.check_output(["docker","image","inspect",a.image,"--format","{{.Id}}"],text=True).strip()
    with LocalSnapshotStore(path) as store:
        accept(task,store,image,a.out.resolve()/task.id,a.replay)

