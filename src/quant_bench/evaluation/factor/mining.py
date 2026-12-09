"""rank-mining-v1. All projections use ranks of the same stocks on the same day."""
from pathlib import Path

import numpy as np
import pandas as pd
from qlib.data.base import Expression
from scipy.stats import rankdata

from ...contracts import CandidateError, DataUnavailable
from ...report import fingerprint
from .expressions import formula, parse, syntax_tree
from ..metrics import member_values, open_to_open_returns, _daily_turnover


def rules_digest(task):
    return fingerprint(dict(
        difficulty=task.difficulty, rules=task.mining_rules.model_dump(mode="json"), horizon=task.horizon,
        library=task.reference_library.digest if task.reference_library else None,
        implementation=[(Path(__file__).parent / p).read_text()
                        for p in ("mining.py", "expressions.py", "../metrics.py", "expressions.py")]))


def validate_expression(source):
    try:
        if not isinstance(parse(syntax_tree(source)), Expression):
            raise CandidateError("submit one series expression")
    except (ArithmeticError, TypeError, OverflowError) as exc:
        raise CandidateError("invalid arithmetic") from exc


def unit_ranks(values):
    ranks = rankdata(values, method="average", axis=0)
    ranks -= ranks.mean(axis=0)
    norm = np.linalg.norm(ranks, axis=0)
    return ranks / np.where(norm > 0, norm, 1.0)


def project(f, y, x):
    """Unit-length centered ranks. Keep original denominators, including near clones."""
    target = np.column_stack((f, y))
    residual = target - x @ np.linalg.lstsq(x, target, rcond=1e-9)[0]
    a, b = residual.T
    return (0.0 if np.linalg.norm(a) < 1e-9 else float(a @ b)), float(a @ a)


def groups(task, session, panel, dates, columns):
    rule = task.mining_rules.group_by
    if rule == "index":
        return {idx: session.snapshot_store.membership_panel(idx, dates, market=task.market)
                .reindex(columns=columns, fill_value=False).to_numpy(dtype=bool)
                for idx in task.universe.split("+")}
    if rule == "volatility":
        close = panel.close.unstack("symbol").sort_index()
        vol = close.pct_change(fill_method=None).rolling(20, min_periods=15).std()
        vol = member_values(panel, vol).loc[dates, columns]
        median = vol.median(axis=1)
        return {"low_vol": vol.le(median, axis=0).to_numpy(),
                "high_vol": vol.gt(median, axis=0).to_numpy()}
    return {}


def tail_return(values, returns, reverse=False):
    # Split boundary ties evenly, independent of column order.
    k = max(1, len(values)//5)
    x = -values if reverse else values
    edge = np.partition(x, k-1)[k-1]
    better = x < edge
    return float((returns[better].sum() + (k-better.sum())*returns[x == edge].mean()) / k)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def scenario(raw, labels, refs, mask, minimum):
    ic, gain, variance, similarities, longs, spreads = [], [], [], [], [], []
    eligible = pairs = possible = 0
    for row, y, x, keep in zip(raw, labels, refs, mask, strict=True):
        allowed = keep & np.isfinite(y)
        n = int(allowed.sum())
        if n < minimum or np.ptp(y[allowed]) == 0:
            continue
        eligible += 1
        possible += n
        ok = allowed & np.isfinite(row) & np.isfinite(x).all(axis=1)
        count = int(ok.sum())
        pairs += count
        if count < minimum or 10*count < 9*n:
            continue
        v, r = row[ok], y[ok]
        if np.ptp(v) == 0 or np.ptp(r) == 0:
            continue
        z = unit_ranks(np.column_stack((v, r, x[ok])))
        f, target, reference = z[:, 0], z[:, 1], z[:, 2:]
        ic.append(float(f @ target))
        if reference.shape[1]:
            incr, residual = project(f, target, reference)
            gain.append(incr)
            variance.append(residual)
            similarities.append(f @ reference)
        top = tail_return(v, r, True)
        longs.append(top)
        spreads.append(top-tail_return(v, r))
    std = float(np.std(ic, ddof=1)) if len(ic) > 1 else 0.0
    return dict(eligible_days=eligible, valid_days=len(ic), pairs=pairs, eligible_pairs=possible,
                coverage=pairs/possible if possible else 0.0,
                rank_ic=mean(ic), rank_icir=mean(ic)/std if std > 1e-10 else None,
                positive_ic_rate=mean(np.array(ic) > 0), incremental_ic=mean(gain),
                residual_variance_ratio=mean(variance), top_quintile_return=mean(longs),
                long_short_return=mean(spreads)), similarities


def aggregate(scenes, penalty):
    x = [s["incremental_ic"] for s in scenes]
    return float(np.mean(x) - penalty*np.std(x, ddof=0))


class MiningStage:
    """Cache stage-bounded immutable inputs for successive trials in this session."""
    def __init__(self, task, session, stage, *, computed=None):
        self.task = task
        self.stage = stage
        self.panel = panel = session.history(stage)
        self.windows = task.mining_rules.windows if stage == "test" else (task.validation,)
        self.labels = pd.concat([open_to_open_returns(panel, window, horizon=task.horizon)
                                 for window in self.windows])
        self.names = []
        refs = []
        for member in task.reference_library.members if task.reference_library else ():
            self.names.append(member["name"])
            expr = member["source"]
            frame = computed[expr] if computed is not None else formula(expr, panel)
            refs.append(frame.reindex_like(self.labels).to_numpy())
        self.refs = np.stack(refs, axis=-1) if refs else np.empty((*self.labels.shape, 0))
        self.masks = groups(task, session, panel, self.labels.index, self.labels.columns)
        self.cuts = []
        for lo, hi in self.windows:
            positions = self.labels.index.slice_indexer(str(lo), str(hi))
            days = np.arange(len(self.labels))[positions]
            if len(days) < task.mining_rules.min_days:
                raise DataUnavailable("insufficient decision days in mining window")
            self.cuts.extend(np.array_split(days, 2) if stage == "validation" else [days])

    def score(self, frame):
        task = self.task
        rules = task.mining_rules
        scores = frame.reindex_like(self.labels).where(self.labels.notna())
        raw, labels = scores.to_numpy(), self.labels.to_numpy()
        full = np.ones(labels.shape, dtype=bool)
        all_stats, sim = scenario(raw, labels, self.refs, full, rules.min_stocks)
        reasons = []
        periods, scenes = [], []
        for i, days in enumerate(self.cuts, 1):
            for name, mask in {"all": full, **self.masks}.items():
                stats, _ = scenario(raw[days], labels[days], self.refs[days], mask[days], rules.min_stocks)
                # Public validation uses two shorter chronological blocks.
                required = rules.min_days if self.stage == "test" else max(2, rules.min_days//2)
                if stats["eligible_days"] < required:
                    raise DataUnavailable(f"too few eligible days in block {i} group {name}")
                if stats["valid_days"] < max(required, .9*stats["eligible_days"]) or stats["coverage"] < .9:
                    reasons.append(f"block {i} group {name}: insufficient coverage or variation")
                stats.update(block=i, group=name)
                (periods if name == "all" else scenes).append(stats)
        if sim:
            avg = np.mean(sim, axis=0)
            j = int(np.argmax(np.abs(avg)))
            all_stats.update(nearest_reference=self.names[j], signed_similarity=float(avg[j]),
                             max_similarity=float(abs(avg[j])))
        turnover = _daily_turnover(scores)
        all_stats.update(eligibility="ineligible" if reasons else "eligible", reasons=reasons,
                         factor_rank_turnover=mean(turnover), periods=periods, scenes=scenes,
                         difficulty=task.difficulty, horizon=task.horizon)
        if scenes and not reasons:
            all_stats["robust_incremental_ic"] = aggregate(scenes, rules.penalty)
        if reasons:
            all_stats[task.primary_metric] = None
        return apply_eligibility(task, all_stats)


def score(task, session, source, stage):
    validate_expression(source)
    if not hasattr(session, "_mining_stages"):
        session._mining_stages = {}
    if stage not in session._mining_stages:
        session._mining_stages[stage] = MiningStage(task, session, stage)
    context = session._mining_stages[stage]
    try:
        values = formula(source, context.panel)
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise CandidateError("invalid formula computation") from exc
    return context.score(values)


def apply_eligibility(task, metrics):
    """Use the full-universe daily mean once per stage, before any group penalty."""
    rules = task.mining_rules
    if rules.rule == "rank-mining-v1":
        return metrics
    threshold = rules.min_residual_variance_ratio
    ratio = metrics["residual_variance_ratio"]
    if ratio is None or not ratio >= threshold:
        metrics["reasons"].append(
            f"redundant with reference library: residual_variance_ratio < {threshold:g}"
            if ratio is not None else "residual_variance_ratio unavailable")
        metrics["eligibility"] = "ineligible"
        metrics[task.primary_metric] = None
    return metrics


# === Auxiliary factor trading returns (from factor_returns.py) ===
from ..portfolio.backtest import score as score_portfolio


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
    row = score_portfolio(strategy, panel, bounds, rules, session.confirmed_open_halt,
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
    from quant_bench.harbor.matrix import check_frozen_market, inputs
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
        check_frozen_market(store, snapshot)
        session = Session(task.model_copy(update={"portfolio": rules.portfolio}), None,
                          lambda *a, **kw: None, snapshot_store=store)
        return dict(task=task.id, submission_sha256=digest, snapshot_sha256=snapshot["sha256"],
                    snapshot_cutoff_date=snapshot["cutoff_date"], trading_rules=rules.portfolio.model_dump(mode="json"),
                    windows=portfolio_returns(session, task, load_json(answer/"factor.json")["source"]))

