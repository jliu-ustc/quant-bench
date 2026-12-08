"""Conditional block resampling for paired differences, keeping prompts and models fixed."""
from pathlib import Path
import argparse

import numpy as np
import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.mining import MiningStage, scenario
from quant_bench.harbor import load_json, store_json, task_source


def daily(context, values):
    raw = values.reindex_like(context.labels).to_numpy()
    labels = context.labels.to_numpy()
    masks = list(context.masks.values()) or [np.ones(labels.shape,dtype=bool)]
    metric = "incremental_ic" if context.names else "rank_ic"
    result = []
    for mask in masks:
        series = np.full(len(labels), np.nan)
        for i in range(len(labels)):
            day = slice(i, i+1)
            stats, _ = scenario(raw[day], labels[day], context.refs[day], mask[day],
                                context.task.mining_rules.min_stocks)
            if stats[metric] is not None:
                series[i] = stats[metric]
        result.append(series)
    return np.stack(result)


def resample(context, x, picks):
    # One draw per date, shared by the two expressions and all groups.
    draws = [x[:,idx] for idx in picks]
    if not context.masks:
        return np.nanmean(np.concatenate(draws,axis=2)[0],axis=1)
    scores = np.concatenate([np.nanmean(arr,axis=2) for arr in draws])
    return scores.mean(axis=0) - context.task.mining_rules.penalty*scores.std(axis=0)


def bootstrap(root, market):
    config = yaml.safe_load(Path("run.yaml").read_text())
    table = load_json(root/"expressions.json")
    rows = {}
    session, frames = None, {}
    with LocalSnapshotStore(Path(config["snapshots"][market])) as store:
        for h in (1,5):
            prefix = f"factor_{market}_{h}d_"
            keys = [prefix+l for l in ("easy","medium","hard")]
            if not all(k in table for k in keys):
                continue
            for k in keys:
                task = Task.load(task_source(k))
                if session is None:
                    session = Session(task,None,lambda *a,**kw:None,snapshot_store=store)
                refs = [m["source"] for m in task.reference_library.members] if task.reference_library else []
                for expr in refs + [table[i] for i in keys]:
                    if expr not in frames:
                        frames[expr] = formula(expr, session.history("test"))
                context = MiningStage(task,session,"test",computed=frames)
                rng = np.random.default_rng(1207)
                picks = []
                for cut in context.cuts:
                    # 2,000 circular moving-block resamples, plus the original dates in row zero.
                    start = rng.integers(len(cut), size=(2000,(len(cut)+9)//10))
                    sample = (start[:,:,None] + np.arange(10)).reshape(2000,-1)[:,:len(cut)]
                    picks.append(np.vstack((cut, cut[sample%len(cut)])))
                # An ineligible expression cannot supply a score or a paired contrast.
                eligible = [i for i in keys if context.score(frames[table[i]])["eligibility"] == "eligible"]
                samples = {i:resample(context,daily(context,frames[table[i]]),picks) for i in eligible}
                contrasts = {}
                for other in keys:
                    if k == other:
                        continue
                    if k not in samples or other not in samples:
                        contrasts[other] = None
                        continue
                    diff = samples[k]-samples[other]
                    contrasts[other] = dict(delta=float(diff[0]),ci95=np.quantile(diff[1:],[.025,.975]).tolist())
                rows[k] = dict(scores={i:float(samples[i][0]) if i in samples else None for i in keys},
                               comparisons=contrasts)
                print(k,contrasts,flush=True)
                store_json(root/f"uncertainty-{market}.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("market",choices=("cn","us"))
    args = p.parse_args()
    bootstrap(args.root,args.market)
