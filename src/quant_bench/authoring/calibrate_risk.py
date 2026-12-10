"""Pre-register development comparisons, calibrate on pre-hidden quarters, and score the 12 tasks."""
import argparse
from functools import partial
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.portfolio import backtest as portfolio
from quant_bench.evaluation.portfolio.allocation import AllocationMonitor, RiskHistory, rules_digest
from quant_bench.evaluation.portfolio.controls import allocate
from quant_bench.evaluation.portfolio.allocation import reference_predictions
from quant_bench.evaluation.drivers.portfolio_risk import RiskEstimate
from quant_bench.run_config import resource_root
from datetime import timedelta
from quant_bench.harbor import store_json

METHODS = ("cash", "equal", "rank", "retain", "risk")
SEEDS = (1907, 2701, 3307)


def session_for(task, store):
    return Session(task, None, lambda *a, **kw: None, snapshot_store=store)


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
    result = portfolio.score(decide, panel, bounds, task.portfolio, halt,
                             signals=signals, monitor=monitor, rebalance_every=task.rebalance_sessions)
    return result, monitor.rows


def quarter_panels(panel, periods, lookback):
    """Include prior volume sessions while starting each backtest at its quarter boundary."""
    dates = panel.index.get_level_values("date")
    sessions = dates.unique().sort_values()
    for period in periods:
        start, end = period.start_time.normalize(), period.end_time.normalize()
        first = sessions.searchsorted(start)
        warmup = sessions[max(0, first - lookback)]
        yield str(period), panel.loc[(dates >= warmup) & (dates <= end)], (start.date(), end.date())


def development(args, store):
    market = args.market
    stats, records, choices = [], [], {}
    periods = pd.period_range(args.first_quarter, args.last_quarter, freq="Q")
    if periods.empty:
        raise ValueError("last quarter precedes first quarter")
    start, end = periods[0].start_time.date(), periods[-1].end_time.date()
    tasks = []
    for path in sorted((resource_root() / "tasks/portfolio").glob("*/task.yaml")):
        base = Task.load(path)
        if base.market == market and base.difficulty == "hard":
            train_start = (periods[0].start_time - pd.DateOffset(years=2)).date()
            tasks.append(base.model_copy(deep=True, update=dict(train=(train_start, start - timedelta(days=1)),
                                                                validation=(start, end))))
    if not tasks:
        raise ValueError(f"no hard portfolio tasks for {market}")

    def compare(task, model, source, panel, history):
        signals = pd.concat([reference_predictions(source, stage, model=model)
                             for stage in ("train", "validation")])
        gains = []
        for quarter, bars, bounds in quarter_panels(panel, periods, task.portfolio.volume_lookback):
            run = partial(native, task, history, bars, bounds, signals, halt=source.confirmed_open_halt)
            ranked, _ = run(method="rank")
            nulls = [run(method="rank", seed=seed)[0]["raw_utility"] for seed in SEEDS]
            timed, _ = run(method="timing")
            steady, _ = run(method="equal", gross=timed["mean_stock_weight"])
            gain = dict(selection=ranked["raw_utility"]-float(np.mean(nulls)),
                        timing=timed["raw_utility"]-steady["raw_utility"])
            gains.append(gain)
            stats.append(dict(task_id=task.id, market=market, horizon=task.horizon, model=model,
                              quarter=quarter, ranked=ranked, shuffled=nulls, timed=timed, steady=steady, **gain))
        frame = pd.DataFrame(gains)
        strong = (frame.mean()>0) & ((frame>0).mean()>=0.75)
        return signals, strong, frame.mean()

    for task in tasks:
        h = task.horizon
        source = session_for(task, store)
        panel = source.history("validation")
        history = RiskHistory(panel)
        # The screening policy precedes calibration and is independent of published limits.
        task.portfolio.max_turnover = 0.20
        task.allocation_rules.tracking_limit_pp = 4.
        task.allocation_rules.quarterly_allowance = 12.
        ridge, strong, means = compare(task, "ridge", source, panel, history)
        chosen, signals = "ridge", ridge
        if not strong.any():
            other, better, other_means = compare(task, "lightgbm", source, panel, history)
            if better.any() and other_means.mean() > means.mean():
                chosen, signals = "lightgbm", other
        choices[task.id] = chosen
        for quarter, bars, bounds in quarter_panels(panel, periods, task.portfolio.volume_lookback):
            task.portfolio.max_turnover = 2.
            ranked, _ = native(task,history,bars,bounds,signals,"rank",source.confirmed_open_halt)
            records.append(dict(task_id=task.id, horizon=h, quarter=quarter, turnover=ranked["mean_turnover"]))
    turnover = round(float(np.clip(np.median([r["turnover"] for r in records]), 0.05, 0.40)),3)
    daily = []
    for task in tasks:
        h = task.horizon
        source = session_for(task, store)
        panel = source.history("validation")
        history = RiskHistory(panel)
        task.portfolio.max_turnover = turnover
        sig = pd.concat([reference_predictions(source, s, model=choices[task.id]) for s in ("train","validation")])
        for quarter, bars, bounds in quarter_panels(panel, periods, task.portfolio.volume_lookback):
            for method in ("equal","retain"):
                _, rows = native(task,history,bars,bounds,sig,method,source.confirmed_open_halt)
                daily.extend((task.id,h,quarter,method,row[2] or 0.) for row in rows)
    obs = pd.DataFrame(daily,columns=["task_id","horizon","quarter","method","te"])
    limit = round(max(0.01, obs[obs.method=="equal"].te.quantile(.99),
                      obs[obs.method=="retain"].te.quantile(.50)),3)
    excess = obs.assign(excess=(obs.te-limit).clip(lower=0)).groupby(["method","task_id","horizon","quarter"]).excess.sum()
    allowance = round(max(0.01, excess.loc["equal"].max(), excess.loc["retain"].quantile(.25)),3)
    store_json(args.out/f"calibration-{market}.json",dict(market=market, versions=choices, max_turnover=turnover,
        tracking_limit_pp=limit, quarterly_allowance=allowance, quarters=list(map(str, periods)),
        snapshot=store.snapshot_sha256, comparison=stats, unrestricted_turnover=records,
        quarterly_excess=[dict(method=k[0],task_id=k[1],horizon=k[2],quarter=k[3],value=v) for k,v in excess.items()]))
    print(market,choices,turnover,limit,allowance,flush=True)


def main():
    parser = argparse.ArgumentParser(description="Calibrate published portfolio risk limits on development quarters")
    parser.add_argument("--market", choices=("cn","us"), required=True)
    parser.add_argument("--first-quarter", required=True)
    parser.add_argument("--last-quarter", required=True)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with LocalSnapshotStore(args.snapshot) as store:
        development(args, store)


if __name__ == "__main__":
    main()
