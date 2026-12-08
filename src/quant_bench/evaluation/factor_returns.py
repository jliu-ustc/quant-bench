from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.metrics import member_values
from quant_bench.evaluation.portfolio import score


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
    row = score(strategy, panel, bounds, rules, session.confirmed_open_halt,
                 signals=signals, rebalance_every=cadence)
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


def trial_returns(trial, trading_task):
    """Apply the supplied same-market transaction rules to a frozen factor submission."""
    from pathlib import Path
    from quant_bench.contracts import Task, DataConflict
    from quant_bench.data.session import Session
    from quant_bench.data.snapshot import LocalSnapshotStore
    from quant_bench.harbor import load_json
    from quant_bench.harbor.matrix import inputs
    from quant_bench.research.runtime import bundle_digest

    trial = Path(trial).resolve()
    task, snapshot, _ = inputs(trial)
    rules = Task.load(trading_task)
    if task.kind != "factor" or not task.mining_rules or rules.kind != "portfolio" or task.market != rules.market:
        raise ValueError("requires a factor trial and a portfolio task from the same market")
    answer = trial / "submission"
    digest = bundle_digest(answer)
    if digest != load_json(trial / "quantbench/execution.json")["submission_sha256"]:
        raise DataConflict("submitted factor changed")
    with LocalSnapshotStore(snapshot["path"], indices=task.snapshot_indices) as store:
        if store.snapshot_sha256 != snapshot["sha256"]:
            raise DataConflict("frozen market snapshot changed")
        session = Session(task.model_copy(update={"portfolio": rules.portfolio}), None,
                          lambda *a, **kw: None, snapshot_store=store)
        return dict(task=task.id, submission_sha256=digest, snapshot_sha256=snapshot["sha256"],
                    trading_rules=rules.portfolio.model_dump(mode="json"),
                    windows=portfolio_returns(session, task, load_json(answer/"factor.json")["source"]))
