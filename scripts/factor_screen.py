"""Freeze a shared price/volume reference set using training data only."""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.metrics import member_values

EXTRA = {
    "Overnight gap": "$open/(Ref($close,1)+0.000001)-1",
    "One day return": "$close/(Ref($close,1)+0.000001)-1",
    "High low spread": "($high-$low)/($open+0.000001)",
    "Two month momentum": "$close/(Ref($close,40)+0.000001)-1",
    "Ten day momentum": "$close/(Ref($close,10)+0.000001)-1",
    "Five day volatility": "Std($close/(Ref($close,1)+0.000001)-1,5)",
    "Range mean": "Mean(($high-$low)/($open+0.000001),10)",
    "Short volume change": "$volume/(Ref($volume,1)+1)",
    "Volume trend": "Mean($volume,5)/(Mean($volume,20)+1)",
    "Volume dispersion": "Std($volume,20)/(Mean($volume,20)+1)",
    "Return volume association": "Corr($volume, $close/(Ref($close,1)+0.000001),20)",
    "Price volume association": "Corr($close,$volume,20)",
    "Range position": "($close-Min($low,20))/(Max($high,20)-Min($low,20)+0.000001)",
    "Illiquidity proxy": "Mean(Abs($close/(Ref($close,1)+0.000001)-1)/($volume*$close+1),10)",
    "Open close average": "Mean(($close-$open)/($open+0.000001),10)",
    "Volume rank": "Rank($volume,10)",
    "Close to high": "$close/(Max($high,10)+0.000001)",
    "Volume weighted drift": "Sum(($close/($open+0.000001)-1)*$volume,10)/(Sum($volume,10)+1)",
    "Relative volatility": "Std($close/(Ref($close,1)+0.000001),5)/(Std($close/(Ref($close,1)+0.000001),20)+0.000001)",
    "Smoothed position": "Mean(($close-$low)/($high-$low+0.000001),5)",
}


def screen(*, walk_forward=False):
    seeds = json.loads(Path("src/quant_bench/factor_seeds.json").read_text())
    pool = seeds + [dict(name=k, source=v) for k, v in EXTRA.items()]
    keep = np.ones(len(pool), dtype=bool)
    corrs = []
    config = yaml.safe_load(Path("run.yaml").read_text())
    for market in ("cn", "us"):
        task = Task.load(f"examples/factor/{market}_daily_001.yaml")
        if walk_forward:
            task.train = (date(2023, 1, 1), date(2024, 12, 31))
        task.universe = "sp500" if market == "us" else "csi300+csi500"
        with LocalSnapshotStore(Path(config["snapshots"][market])) as store:
            panel = Session(task, None, lambda *a, **kw: None, snapshot_store=store).history("train")
            mask = panel.in_universe.unstack("symbol").iloc[45:]
            ranks = []
            for i, row in enumerate(pool):
                data = member_values(panel, formula(row["source"], panel)).loc[mask.index]
                coverage = data.notna().sum().sum()/mask.sum().sum()
                print(market, row["name"], round(coverage, 4), flush=True)
                keep[i] &= coverage >= .90
                ranks.append(data.rank(axis=1, pct=True).to_numpy().ravel())
            corrs.append(np.corrcoef(np.nan_to_num(np.array(ranks) - .5)))
    selected = []
    for i in range(len(pool)):
        if keep[i] and all(abs(c[i, j]) < .93 for c in corrs for j in selected):
            selected.append(i)
    assert selected[:6] == list(range(6)) and len(selected) >= 20
    doc = dict(schema_version=1, selected_through=str(task.train[1]), factors=[pool[i] for i in selected])
    out = Path("factor-library/research") / ("mining-wfo-v1.json" if walk_forward else "mining-v1.json")
    with out.open("x") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(len(selected), "selected", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--walk-forward", action="store_true")
    screen(**vars(parser.parse_args()))
