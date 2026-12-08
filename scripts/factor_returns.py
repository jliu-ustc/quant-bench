"""Optional fee-aware long-only attribution. No dependency from the official IC verifier."""
import argparse
import csv
from pathlib import Path

import yaml

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.metrics import member_values
from quant_bench.evaluation.portfolio import score
from quant_bench.harbor import load_json, store_json, task_source


def toward_equal_weights(account, limits, names):
    current = account["weights"]
    investable = 1 - sum(account.get("exit_weights", {}).values())
    target = {s: min(limits["max_weight"], investable/len(names)) for s in names}
    delta = {s: target.get(s, 0.) - w for s,w in current.items()}
    distance = sum(map(abs, delta.values()))
    step = min(1., limits["max_turnover"]/distance) if distance else 0.
    return {s: max(0., w + step*delta[s]) for s,w in current.items()}


def top_quintile(day, account, limits, signal):
    names = sorted(signal, key=lambda s: (-signal[s], s))[:len(signal)//5]
    return toward_equal_weights(account, limits, names)


def universe_equal_weight(day, account, limits, signal):
    return toward_equal_weights(account, limits, account["weights"])


def simulate(session, panel, bounds, strategy, signals, cadence):
    rules = session.task.portfolio
    row = score(None, panel, bounds, rules, session.confirmed_open_halt,
                strategy=strategy, signals=signals, rebalance_every=cadence)
    row.update(start=str(bounds[0]), end=str(bounds[1]), rebalance_every=cadence,
               net_return=(1+row["arr"])**(row["sessions"]/252)-1,
               fee_rate=row["fees"]/rules.initial_cash)
    return row


def portfolio_returns(session, task, source, *, benchmarks=None):
    panel = session.history("test")
    signals = member_values(panel, formula(source, panel))
    benchmarks = {} if benchmarks is None else benchmarks
    windows = []
    for bounds in task.mining_rules.windows:
        # Both accounts use decision-day membership and identical execution rules.
        # Do not filter positions by future label availability.
        def paired(cadence):
            key = (bounds, cadence)
            if key not in benchmarks:
                benchmarks[key] = simulate(session, panel, bounds, universe_equal_weight, None, cadence)
            benchmark = benchmarks[key]
            row = simulate(session, panel, bounds, top_quintile, signals, cadence)
            row.update(benchmark=benchmark, active_return=row["net_return"] - benchmark["net_return"])
            return row

        row = paired(1)
        if task.horizon == 5:
            row["five_day"] = paired(5)
        windows.append(row)
    return windows


def write_trading_table(path, results):
    fields = ("net_return", "sr", "mdd", "mean_turnover", "fees", "fee_rate")
    columns = ["task_id", "strategy", "start", "end", "rebalance_every", "sessions",
               "active_return", *fields, *("benchmark_"+k for k in fields)]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for task_id, accounts in results.items():
            for label, windows in accounts.items():
                for daily in windows:
                    for r in (daily, daily.get("five_day")):
                        if r is None:
                            continue
                        line = {k:r[k] for k in columns if k in r}
                        line.update({"benchmark_"+k:r["benchmark"][k] for k in fields})
                        writer.writerow(dict(task_id=task_id, strategy=label, **line))


def run(root, market, *, baseline=False):
    cfg = yaml.safe_load(Path("run.yaml").read_text())
    with LocalSnapshotStore(Path(cfg["snapshots"][market])) as store:
        records = load_json(root/f"baseline-{market}.json") if baseline else load_json(root/"expressions.json")
        sample = Task.load(f"examples/portfolio/{market}_daily_001.yaml")
        out = root/(("controls" if baseline else "model")+f"-returns-{market}.json")
        results = {}
        session = None
        for key, record in records.items():
            t = Task.load(task_source(key))
            if t.market != market:
                continue
            periods = (t.train, t.validation, t.test, t.universe, t.mining_rules.windows)
            if session is None or periods != previous:
                spec = sample.model_copy(update=dict(train=t.train, validation=t.validation, test=t.test, universe=t.universe))
                session = Session(spec, None, lambda *a,**kw:None, snapshot_store=store)
                previous, cache, benchmarks = periods, {}, {}
            if baseline:
                sources = {name:record["test"][name]["source"] for name in ("Five-day reversal","interaction")}
                sources.update({k:record["test"][v]["source"] for k,v in record["selected"].items()
                                if v is not None})
            else:
                sources = {"model":record}
            results[key] = {}
            for label, source in sources.items():
                cache_key = (source, t.horizon)
                if cache_key not in cache:
                    cache[cache_key] = portfolio_returns(session, t, source, benchmarks=benchmarks)
                results[key][label] = cache[cache_key]
            store_json(out,results)
            print(key, list(results[key]), flush=True)
        write_trading_table(out.with_suffix(".csv"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("market",choices=("cn","us"))
    parser.add_argument("--baseline",action="store_true")
    args = parser.parse_args()
    run(args.root,args.market,baseline=args.baseline)
