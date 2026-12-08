"""Pre-register development comparisons, calibrate on pre-hidden quarters, and score the 12 tasks."""
import argparse
import fcntl
from functools import partial
import json
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation import portfolio
from quant_bench.evaluation.allocation import AllocationMonitor, RiskHistory, rules_digest
from quant_bench.evaluation.allocation_controls import allocate
from quant_bench.evaluation.allocation_signals import fixed_signals
from quant_bench.research.portfolio_risk import RiskEstimate
from quant_bench.walk_forward import expand
from quant_bench.harbor import store_json

METHODS = ("cash", "equal", "rank", "retain", "risk")
DEV_QUARTERS = ("2024Q3", "2024Q4", "2025Q1", "2025Q2")
SEEDS = (1907, 2701, 3307)
# Predeclared: informative if positive mean paired utility gain AND wins in >=3 of 4 quarters.


def task_for(market, horizon, level, fold):
    return expand(Task.load(f"tasks/portfolio/{market}_{horizon}d_{level}.yaml"))[fold-1]


def session_for(task, store):
    return Session(task, None, lambda *a, **kw: None, snapshot_store=store)


def archive_features(args, task, store, end):
    if not args.features:
        return None
    # Only accept an explicitly provided operator-side cache from the existing
    # full-universe prediction task with the same source, fold and snapshot.
    from quant_bench.evaluation.forecast import rules_digest as forecast_digest
    prediction = expand(Task.load(f"tasks/prediction/{task.market}_1d_easy.yaml"))[task.walk_forward_fold-1]
    folder = args.features/f"{task.market}{task.walk_forward_fold}"
    reference = json.loads((folder/prediction.id/"result.json").read_text())
    if reference["snapshot_sha256"] != store.snapshot_sha256 or reference["rules_sha256"] != forecast_digest(prediction):
        raise ValueError("operator prediction feature cache is not compatible")
    path = folder/f"{store.snapshot_sha256}-{prediction.feature_library.digest}-{task.train[0]}-{task.test[1]}.parquet"
    return pd.read_parquet(path, filters=[("date", "<=", pd.Timestamp(end))])


def native(task, history, panel, bounds, signals, method, halt, *, seed=None, gross=None):
    monitor = AllocationMonitor(task, panel, history)
    def decide(day, state, constraints, pred):
        packet = constraints.pop("risk_packet", None)
        if packet:
            estimator = RiskEstimate.unpack(packet)
            constraints["estimate_tracking_error"] = lambda targets: estimator.candidate(targets, state.get("exit_weights", {}))
        if seed is not None:
            names = sorted(pred)
            perm = sorted(names, key=lambda s: hashlib.sha256(f"{seed}/{s}".encode()).digest())
            pred = dict(zip(names, (pred[k] for k in perm)))
        if gross is not None:
            names = state["weights"]
            target = min(gross, 1-sum(state.get("exit_weights",{}).values())) / len(names)
            delta = sum(abs(target-w) for w in names.values())
            step = min(1., constraints["max_turnover"]/max(delta,1e-15))
            return {s:max(0.,w+step*(target-w)) for s,w in names.items()}
        return allocate(method, day, None, state, constraints, pred)
    result = portfolio.score(None, panel, bounds, task.portfolio, halt,
                             signals=signals, strategy=decide, monitor=monitor)
    return result, monitor.rows


def development(args, store):
    market = args.market
    stats, records, choices = [], [], {}
    # Reproduce the published signal selection and risk limits. Only execution
    # changed in v2; the definitions of the 12 benchmark questions stay fixed.
    def calibration_task(horizon):
        return task_for(market, horizon, "hard", 1).with_v1_allocation_execution()

    task = calibration_task(1)
    features = archive_features(args, task, store, task.validation[1])
    source = session_for(task, store)
    panel = source.history("validation")
    history = RiskHistory(panel)
    quarters = {}
    for name in DEV_QUARTERS:
        period = pd.Period(name, freq="Q")
        bounds = period.start_time.date(), period.end_time.date()
        mask = panel.index.get_level_values("date").to_period("Q") == period
        quarters[name] = (panel.loc[mask], bounds)

    def compare(task):
        ses = session_for(task, store)
        signals = pd.concat([fixed_signals(ses, stage, features=features)
                             for stage in ("train", "validation")])
        gains = []
        for quarter, (bars, bounds) in quarters.items():
            run = partial(native, task, history, bars, bounds, signals, halt=source.confirmed_open_halt)
            ranked, _ = run(method="rank")
            nulls = [run(method="rank", seed=seed)[0]["raw_utility"] for seed in SEEDS]
            timed, _ = run(method="timing")
            steady, _ = run(method="equal", gross=timed["mean_stock_weight"])
            gain = dict(selection=ranked["raw_utility"]-float(np.mean(nulls)),
                        timing=timed["raw_utility"]-steady["raw_utility"])
            gains.append(gain)
            stats.append(dict(market=market, horizon=task.horizon, model=task.allocation_rules.signal_model,
                              quarter=quarter, ranked=ranked, shuffled=nulls, timed=timed, steady=steady, **gain))
        frame = pd.DataFrame(gains)
        strong = (frame.mean()>0) & ((frame>0).sum()>=3)
        return signals, strong, frame.mean()

    for h in (1,5):
        task = calibration_task(h)
        # The screening policy precedes calibration and is independent of published limits.
        task.portfolio.max_turnover = 0.20
        task.allocation_rules.signal_model = "ridge"
        task.allocation_rules.tracking_limit_pp = 4.
        task.allocation_rules.quarterly_allowance = 12.
        ridge, strong, means = compare(task)
        chosen, signals = "ridge", ridge
        if not strong.any():
            task.allocation_rules.signal_model = "lightgbm"
            other, better, other_means = compare(task)
            if better.any() and other_means.mean() > means.mean():
                chosen, signals = "lightgbm", other
        choices[str(h)] = chosen
        for quarter,(bars,bounds) in quarters.items():
            task.portfolio.max_turnover = 2.
            ranked, _ = native(task,history,bars,bounds,signals,"rank",source.confirmed_open_halt)
            records.append(dict(horizon=h, quarter=quarter, turnover=ranked["mean_turnover"]))
    turnover = round(float(np.clip(np.median([r["turnover"] for r in records]), 0.05, 0.40)),3)
    daily = []
    for h in (1,5):
        task = calibration_task(h)
        task.portfolio.max_turnover = turnover
        task.allocation_rules.signal_model = choices[str(h)]
        ses = session_for(task,store)
        sig = pd.concat([fixed_signals(ses,s) for s in ("train","validation")])
        for quarter,(bars,bounds) in quarters.items():
            for method in ("equal","retain"):
                _, rows = native(task,history,bars,bounds,sig,method,source.confirmed_open_halt)
                daily.extend((h,quarter,method,row[2] or 0.) for row in rows)
    obs = pd.DataFrame(daily,columns=["horizon","quarter","method","te"])
    limit = round(max(0.01, obs[obs.method=="equal"].te.quantile(.99),
                      obs[obs.method=="retain"].te.quantile(.50)),3)
    excess = obs.assign(excess=(obs.te-limit).clip(lower=0)).groupby(["method","horizon","quarter"]).excess.sum()
    allowance = round(max(0.01, excess.loc["equal"].max(), excess.loc["retain"].quantile(.25)),3)
    store_json(args.out/f"calibration-{market}.json",dict(market=market, versions=choices, max_turnover=turnover,
        tracking_limit_pp=limit, quarterly_allowance=allowance, quarters=DEV_QUARTERS,
        snapshot=store.snapshot_sha256, comparison=stats, unrestricted_turnover=records,
        quarterly_excess=[dict(method=k[0],horizon=k[1],quarter=k[2],value=v) for k,v in excess.items()]))
    print(market,choices,turnover,limit,allowance,flush=True)


def bundle_source(method):
    from quant_bench.evaluation import allocation_controls
    source = Path(allocation_controls.__file__).read_text()
    return source + "\n\ndef compute_weights(as_of_date, history, portfolio, constraints, signals):\n" + (
        f"    return allocate({method!r}, as_of_date, history, portfolio, constraints, signals)\n")


def formal(args, store, fold):
    from quant_bench.runner import Run
    from quant_bench.research.runtime import bundle_digest
    from quant_bench.grading import grade_run
    image = subprocess.check_output(["docker","image","inspect","--format","{{.Id}}",args.image],text=True).strip()
    calibration = json.loads((args.out/f"calibration-{args.market}.json").read_text())
    seed = task_for(args.market,1,"easy",fold)
    features = archive_features(args,seed,store,seed.test[1])
    for h in (1,5):
        initial = task_for(args.market,h,"easy",fold)
        if initial.allocation_rules.signal_model != calibration["versions"][str(h)]:
            raise ValueError("publish the development-selected signal model before hidden testing")
        warm = session_for(initial,store)
        for stage in ("train","validation","test"):
            fixed_signals(warm,stage,features=features)
        del warm
        for level in ("easy","medium","hard"):
            task = task_for(args.market,h,level,fold)
            if level != "easy" and task.portfolio.max_turnover != calibration["max_turnover"]:
                raise ValueError("unpublished turnover calibration")
            if level == "hard" and (task.allocation_rules.tracking_limit_pp != calibration["tracking_limit_pp"]
                    or task.allocation_rules.quarterly_allowance != calibration["quarterly_allowance"]):
                raise ValueError("unpublished risk calibration")
            # Immutable snapshot panels may be reused by tasks sharing these exact dates.
            shared = session_for(task,store)
            panel = shared.history("test")
            for method in METHODS:
                dest = args.out/"formal"/task.id/method
                dest.mkdir(parents=True,exist_ok=True)
                marker = dest/"completed.json"
                if marker.exists():
                    previous = json.loads(marker.read_text())
                    if (previous["rules_sha256"] != rules_digest(task) or previous["snapshot_sha256"] != store.snapshot_sha256
                            or previous["image"] != image or previous["control_sha256"] != hashlib.sha256(bundle_source(method).encode()).hexdigest()):
                        raise ValueError("existing result has different rules, control, image or snapshot")
                    continue
                run = Run(task,None,dest,snapshot_store=store)
                try:
                    run.session.partitions["test"] = panel
                    run.session.memberships["test"] = shared.membership("test")
                    run.pin_market()
                    bundle = run.report.path/"submissions/0.bundle"
                    bundle.mkdir(mode=0o755)
                    (bundle/"strategy.py").write_text(bundle_source(method))
                    run.freeze_bundle(dict(candidate=0,bundle="submissions/0.bundle",sha256=bundle_digest(bundle),image=image))
                    result = run.finish("completed")
                finally:
                    run.close()
                if result["status"] != "scored":
                    raise RuntimeError(f"{task.id} {method}: {result.get('error',result['status'])} in {run.report.path}")
                if method == "risk" and level == "hard" and h == 5 and fold == 1:
                    replay = grade_run(task,run.report.path,dest/"replay",None,snapshot_store=store)
                    if replay["metrics"] != result["metrics"]:
                        raise ValueError("frozen metrics differ")
                    for filename in ("allocation-risk.parquet","nav.parquet","trades.parquet"):
                        pd.testing.assert_frame_equal(pd.read_parquet(run.report.path/filename),
                                                      pd.read_parquet(dest/"replay"/filename),check_exact=True)
                store_json(marker,dict(task_id=task.id,method=method,run=str(run.report.path),metrics=result["metrics"],
                    status=result["status"],snapshot_sha256=store.snapshot_sha256,rules_sha256=result["rules_sha256"],
                    image=image,control_sha256=hashlib.sha256(bundle_source(method).encode()).hexdigest(),
                    primary_metric=task.primary_metric))
                print(task.id,method,result["metrics"][task.primary_metric], flush=True)
            del shared, panel


def smoke(args, store):
    """Exercise the public tools, the published data file, and a frozen candidate replay."""
    from quant_bench.grading import grade_run
    from quant_bench.runner import Run

    task = task_for(args.market, 1, "hard", 1)
    folder = args.out / f"tool-smoke-{args.market}"
    run = Run(task, None, folder, snapshot_store=store)
    strategy = """def compute_weights(as_of_date, history, portfolio, constraints, signals):
    assert set(signals) == set(portfolio['weights']) == set(constraints['annual_volatility'])
    assert history.date.max() == constraints['market_dates'][-1] == as_of_date
    assert constraints['horizon'] == 1 and len(constraints['market_returns']) <= 60
    assert constraints['estimate_tracking_error']({}) is None
    return {}
"""
    research = f"""from pathlib import Path
import pandas as pd
data = pd.read_csv('/data/train/bars.csv')
assert data.date.max() <= '{task.train[1]}' and data.signal.notna().any()
assert data.loc[data.date < '2023-04-01', 'signal'].isna().all()
assert {{'open', 'high', 'low', 'close', 'volume', 'y'}} <= set(data)
Path('model').mkdir()
Path('model/strategy.py').write_text({strategy!r})
"""
    try:
        python = run.dispatch("run_python", {"source": research}, "research")
        if python["exit_code"] != 0:
            raise RuntimeError(str(python))
        trial = run.dispatch("trial", {"bundle_dir": "model"}, "validation")
        if (trial["status"] != "ok" or trial["metrics"]["portfolio_utility"] != 0
                or len(trial["metrics"]["quarters"]) != 2):
            raise RuntimeError(str(trial))
        receipt = run.dispatch("submit_final", {"candidate": trial["candidate"]}, "commit")
        result = run.finish("completed")
    finally:
        run.close()
    if result["status"] != "scored" or receipt["status"] != "frozen":
        raise RuntimeError(str(result))
    replay = grade_run(task, run.report.path, folder/"replay", None, snapshot_store=store)
    if replay.get("metrics") != result["metrics"] or replay["market_data_checks"]["changed"]:
        raise ValueError("candidate replay mismatch")
    store_json(folder/"acceptance.json", dict(status=result["status"], validation_score=trial["metrics"]["portfolio_utility"],
               validation_quarters=[q["quarter"] for q in trial["metrics"]["quarters"]],
               hidden_score=result["metrics"]["portfolio_utility"], frozen=receipt["status"],
               replay_checks=replay["market_data_checks"], run=str(run.report.path)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("calibrate", "formal", "smoke"))
    parser.add_argument("market", choices=("cn","us"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--config",type=Path,default=Path("run.yaml"))
    parser.add_argument("--features",type=Path,help="optional snapshot-verified prediction acceptance cache")
    parser.add_argument("--fold",type=int,choices=(1,2,3))
    parser.add_argument("--image", default="quant-bench-research:2")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=True,parents=True)
    path = args.config.resolve().parent/yaml.safe_load(args.config.read_text())["snapshots"][args.market]
    with LocalSnapshotStore(path) as store:
        if args.phase == "calibrate":
            development(args,store)
        elif args.phase == "smoke":
            smoke(args,store)
        else:
            for number in ([args.fold] if args.fold else (1, 2, 3)):
                # Two invocations may resume the same experiment. Publish each fold once.
                with (args.out / f".formal-{args.market}-{number}.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    formal(args, store, number)


if __name__ == "__main__":
    main()

