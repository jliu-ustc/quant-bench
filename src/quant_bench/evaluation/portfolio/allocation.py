"""One causal, isolated strategy interpreter per scored portfolio."""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from quant_bench.contracts import CandidateError
from quant_bench.data.session import FIELDS
from quant_bench.data.session import member_rows
from quant_bench.research.runtime import container





def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise CandidateError("scoring time limit exceeded")
    return seconds


@contextmanager
def strategy_process(image, bundle, panel, deadline, step_seconds, *, features=None, fraction_only=False,
                     allocation_start=None):
    scripts = Path(__file__).parents[1] / "drivers"
    driver = (scripts / "history.py").read_text() + "\n" + (scripts / "allocate.py").read_text()
    visible = member_rows(panel)[list(FIELDS)]
    if features is not None:
        visible = visible.join(features.drop(columns=list(FIELDS), errors='ignore'))
    bars = visible.reset_index().sort_values(["date", "symbol"])
    with ExitStack() as stack:
        mounts = [(bundle, "/bundle")]
        if allocation_start is not None:
            import numpy as np
            import pandas as pd
            driver = "\n".join((scripts / f).read_text() for f in
                               ("history.py", "portfolio_risk.py", "portfolio_driver.py"))
            prior = bars.date < pd.Timestamp(allocation_start)
            seed = bars.loc[prior].copy()
            symbols, names = pd.factorize(seed.symbol)
            dates, days = pd.factorize(seed.date)
            path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "history.npz"
            np.savez(path, symbols=symbols, names=np.asarray(names,dtype=str), dates=dates,
                     days=days.strftime("%Y-%m-%d").to_numpy(dtype=str),
                     fields=np.array(FIELDS), values=seed[list(FIELDS)].to_numpy(dtype=float))
            path.chmod(0o444)
            mounts.append((path, "/history.npz"))
            bars = bars.loc[~prior]
            del seed
        daily = iter(bars.groupby("date", sort=True))
        head = next(daily, None)
        name = stack.enter_context(container(image, remaining(deadline), mounts))
        parent, child = socket.socketpair()
        with parent, child, parent.makefile("rb") as replies:
            proc = subprocess.Popen(["docker", "exec", "-i", name, "python", "-I", "-u", "-c", driver,
                                     *(["fraction"] if fraction_only else [])],
                                    stdin=child, stdout=child, stderr=subprocess.DEVNULL)
            child.close()

            def decide(day, portfolio, constraints, signals):
                nonlocal head
                visible = []
                while head is not None and head[0] <= day:
                    stamp, rows = head
                    rows = rows.assign(date=stamp.date().isoformat())
                    visible.extend(rows.astype(object).where(rows.notna(), None).to_dict("records"))
                    head = next(daily, None)
                request = [day.date().isoformat(), visible, portfolio, constraints, signals]
                end = min(deadline, time.monotonic() + step_seconds)
                try:
                    parent.settimeout(remaining(end))
                    parent.sendall(json.dumps(request, allow_nan=False).encode() + b"\n")
                    parent.settimeout(remaining(end))
                    response = replies.readline(1 << 20)
                    if not response.endswith(b"\n"):
                        raise CandidateError("strategy failed to load or produce a weight map")
                    return json.loads(response)
                except TimeoutError as exc:
                    raise CandidateError("strategy decision time limit exceeded") from exc
                except (OSError, ValueError) as exc:
                    raise CandidateError("invalid strategy response") from exc
            try:
                yield decide
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


# === Fixed upstream ridge signals ===
"""Full-pool ridge forecasts. Public research history is walk-forward; scoring uses the frozen train fit."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ...report import fingerprint
from quant_bench.templates.ridge_template import fit
from ..metrics import open_to_open_returns


@lru_cache(maxsize=1)
def signal_version():
    root = Path(__file__).parents[2]
    paths = ("evaluation/portfolio/allocation.py", "templates/ridge_template.py", "evaluation/factor/expressions.py",
             "evaluation/factor/expressions.py", "evaluation/metrics.py", "evaluation/factor/expressions.py", "data/session.py")
    return fingerprint([(path, hashlib.sha256((root / path).read_bytes()).hexdigest()) for path in paths])


def cache_path(session, stage, model):
    task = session.task
    if session.snapshot_store is None:
        raise ValueError("graded allocation requires a frozen market snapshot")
    key = fingerprint(dict(version=signal_version(), snapshot=session.snapshot_store.snapshot_sha256,
                           universe=task.universe, market=task.market, train=list(map(str, task.train)),
                           bounds=list(map(str, getattr(task, stage))), horizon=task.horizon, stage=stage,
                           model=model))
    cache = Path(os.environ.get("QUANT_BENCH_PORTFOLIO_CACHE", "runs/portfolio-inputs")).resolve()
    return cache / key / "signals.parquet"


def _predict(rows, train, features, model):
    if model == "lightgbm":
        from lightgbm import LGBMRegressor
        labeled = train.loc[train.y.notna()]
        selected = np.linspace(0, len(labeled)-1, min(len(labeled), 49152), dtype=int)
        sample = labeled.iloc[selected]
        tree = LGBMRegressor(n_estimators=50, num_leaves=15, min_child_samples=100,
                             learning_rate=0.04, random_state=1208, n_jobs=1,
                             deterministic=True, force_col_wise=True, verbosity=-1)
        tree.fit(sample[features], sample.y)
        return np.round(tree.predict(rows[features]), 12)
    chosen = fit(train.iloc[i:i+8192] for i in range(0, len(train), 8192))
    out = []
    for start in range(0, len(rows), 8192):
        block = rows.iloc[start:start+8192][features].to_numpy(dtype=np.float64, copy=True)
        block[~np.isfinite(block)] = 0.
        out.append(block @ chosen["coef"] + chosen["bias"])
    return np.round(np.concatenate(out), 12)


def build(session, stage, features=None, model="ridge"):
    from ..factor.expressions import factors
    from ..factor.expressions import factor_bars
    task = session.task
    panel = session.history(stage)
    if features is None:
        features = factor_bars(panel).join(factors(panel)).astype("float32")
    members = panel.in_universe
    frame = features.reindex(panel.index[members]).swaplevel().sort_index()
    if len(frame.columns) != 164 or frame.index.has_duplicates:
        raise ValueError("expected six bars and 158 ordered features for the full membership panel")
    columns = list(frame)
    dates = frame.index.get_level_values("date")
    labels = open_to_open_returns(panel, task.train, horizon=task.horizon)
    y = labels.rename_axis(index="date", columns="symbol").stack()
    train = frame.loc[str(task.train[0]):str(task.train[1])].copy()
    train["y"] = y.reindex(train.index)
    target = frame.loc[str(getattr(task, stage)[0]):str(getattr(task, stage)[1])]
    with threadpool_limits(limits=1, user_api="blas"):
        if stage == "train":
            # Refit at calendar-quarter boundaries. Only labels whose exit open preceded
            # the first decision of the block are admissible. First block is warm-up.
            days = pd.DatetimeIndex(dates.unique()).sort_values()
            predictions = pd.Series(np.nan, index=target.index, name="signal")
            for _, group in target.groupby(target.index.get_level_values("date").to_period("Q")):
                first = group.index[0][0]
                eligible = days[days < first]
                if len(eligible) <= task.horizon + 1:
                    continue
                cutoff = eligible[-(task.horizon + 2)]
                prior = train.loc[:cutoff]
                if prior.y.notna().any():
                    predictions.loc[group.index] = _predict(group, prior, columns, model)
        else:
            predictions = pd.Series(_predict(target, train, columns, model),
                                    index=target.index, name="signal")
    return predictions.unstack("symbol")


def reference_predictions(session, stage, *, model):
    path = cache_path(session, stage, model)
    if not path.exists():
        values = build(session, stage, model=model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet") as tmp:
            values.to_parquet(tmp.name)
            # Readers only see complete immutable files, even across concurrent tasks.
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass
    values = pd.read_parquet(path)
    bounds = getattr(session.task, stage)
    membership = session.membership(stage).loc[str(bounds[0]):str(bounds[1])]
    present = values.notna().reindex_like(membership).fillna(False)
    expected = membership.copy()
    if stage == "train":
        expected.loc[expected.index.to_period("Q") == expected.index[0].to_period("Q")] = False
    if (not values.index.equals(membership.index) or set(values.columns) - set(membership.columns)
            or not np.array_equal(present.to_numpy(), expected.to_numpy())
            or np.isinf(values.to_numpy()).any()):
        raise ValueError("fixed predictions do not cover precisely the eligible stocks and sessions")
    digest = hashlib.sha256(pd.util.hash_pandas_object(values, index=True).values.tobytes()
                            + repr(tuple(values.columns)).encode()).hexdigest()
    session.event("source", interface="end_to_end_reference_predictions",
                  params={"stage":stage,"horizon":session.task.horizon}, rows=int(present.sum().sum()), sha256=digest)
    return values


# === Allocation scoring and risk monitor ===
"""Graded allocation on the ordinary exchange simulator, with risk measured on actual positions."""
import hashlib
import time
from statistics import fmean
from pathlib import Path

import numpy as np
import pandas as pd

from ...report import fingerprint
from quant_bench.evaluation.drivers.portfolio_risk import ANNUAL_SESSIONS, LOOKBACK, MIN_OBS, fit_risk


def rules_digest(task):
    root = Path(__file__).parents[2]
    files = ("evaluation/portfolio/allocation.py", "evaluation/portfolio/backtest.py",
             "evaluation/__init__.py", "evaluation/drivers/portfolio_risk.py", "evaluation/drivers/portfolio_driver.py",
             "evaluation/drivers/history.py")
    sources = {f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
    return fingerprint(dict(level=task.difficulty, rule=task.allocation_rules.model_dump(), trading=task.portfolio.model_dump(),
                            horizon=task.horizon, rebalance_sessions=task.rebalance_sessions,
                            holding_list=task.holding_list.model_dump() if task.holding_list else None,
                            ranking=task.ranking.model_dump() if task.ranking else None, sources=sources))


class RiskHistory:
    def __init__(self, panel):
        close = panel.close.unstack("symbol").sort_index()
        membership = panel.in_universe.unstack("symbol").reindex_like(close)
        values = close.to_numpy(dtype=float)
        usable = np.isfinite(values) & (values > 0)
        ret = np.full_like(values, np.nan)
        np.divide(values[1:], values[:-1], out=ret[1:], where=usable[1:] & usable[:-1])
        ret -= 1
        self.returns = ret
        self.dates = close.index
        self.symbols = close.columns
        self.members = membership.to_numpy(dtype=bool)
        market = np.where(self.members[:-1] & np.isfinite(ret[1:]), ret[1:], np.nan)
        count = np.isfinite(market).sum(axis=1)
        self.market = np.r_[0., np.nansum(market, axis=1) / np.maximum(count, 1)]

    def window(self, known_date):
        end = self.dates.get_loc(known_date) + 1
        return slice(max(0,end-LOOKBACK),end)

    def model(self, known_date, member_date, held):
        members = self.members[self.dates.get_loc(member_date)]
        used = members | held
        window = self.window(known_date)
        return fit_risk(self.symbols[used], members[used], self.returns[window][:,used],
                        self.market[window]), used


class AllocationMonitor:
    def __init__(self, task, panel, history=None):
        self.task = task
        self.history = history or RiskHistory(panel)
        self.hard = task.allocation_rules.risk_limit_enabled
        self.rows = []

    def constraints(self, day, state, rules):
        hist = self.history
        window = hist.window(day)
        members = hist.members[hist.dates.get_loc(day)]
        sample = hist.returns[window][:, members]
        valid = np.isfinite(sample).sum(axis=0)
        mean = np.nansum(sample, axis=0) / np.maximum(valid, 1)
        variance = np.nansum((sample - mean) ** 2, axis=0) / np.maximum(valid - 1, 1)
        vol = np.sqrt(ANNUAL_SESSIONS * variance)
        rules.update(ranking=bool(self.task.ranking), minimum_weight=self.task.holding_list.minimum_weight if self.task.holding_list else 0.,
                     horizon=self.task.horizon, market_dates=hist.dates[window].strftime("%Y-%m-%d").tolist(),
                     market_returns=hist.market[window].tolist(),
                     annual_volatility={s: float(v) if n >= MIN_OBS else None
                                        for s, v, n in zip(hist.symbols[members], vol, valid)})
        if self.hard:
            held = hist.symbols.isin(state.get("exit_weights", {}))
            model, _ = hist.model(day, day, held)
            rules.update(tracking_limit_pp=self.task.allocation_rules.tracking_limit_pp,
                         quarterly_allowance=self.task.allocation_rules.quarterly_allowance,
                         risk_packet=model.packet())
        return rules

    def observe(self, known_day, execution_day, holdings, cash):
        # At the execution open, overnight moves and actual fills are known. The
        # latest complete daily return is still that of the preceding close.
        weights = holdings / (cash + holdings.sum())
        error = None
        if self.hard and weights.sum() > 0:
            model, used = self.history.model(known_day, execution_day, weights > 0)
            error = model.estimate_vector(weights[used])
        limit = self.task.allocation_rules.tracking_limit_pp
        excess = max(0., error-limit) if error is not None else 0.
        self.rows.append((execution_day, float(weights.sum()), error, excess))

    def result(self, nav, output):
        frame = pd.DataFrame(self.rows, columns=["execution_date","stock_weight","tracking_error_pp","excess_pp"])
        returns = np.diff(nav) / np.asarray(nav[:-1])
        variance = returns.var(ddof=1) if len(returns) > 1 else 0.
        utility = float(ANNUAL_SESSIONS * (returns.mean() - self.task.allocation_rules.risk_aversion * variance))
        excess = float(frame.excess_pp.sum())
        allowance = self.task.allocation_rules.quarterly_allowance
        passed = not self.hard or excess <= allowance
        if output is not None:
            frame.to_parquet(output/"allocation-risk.parquet", index=False)
        return dict(portfolio_utility=utility if passed else min(0.,utility), raw_utility=utility,
                    risk_qualified=passed, cumulative_excess_pp_days=excess,
                    breach_days=int((frame.excess_pp > 0).sum()), mean_stock_weight=float(frame.stock_weight.mean()))



def allocation_inputs(task, panel):
    """Compute decision-close inputs in stable symbol order, preserving index membership."""
    members = panel.in_universe.unstack("symbol").fillna(False).sort_index(axis=1)
    if task.holding_list:
        return members & (members.cumsum(axis=1) <= task.holding_list.count), None
    if task.ranking:
        closes = panel.close.unstack("symbol").reindex_like(members)
        change = closes.pct_change(task.ranking.lookback_sessions, fill_method=None)
        return None, change.where(members).rank(axis=1, ascending=False, method="min")
    return None, None


def score_portfolio(task, session, root, image, stage, *, output=None, deadline):
    from . import backtest as portfolio
    panel = session.history(stage)
    bounds = getattr(task, stage)
    monitor = AllocationMonitor(task, panel)
    holding_list, rankings = allocation_inputs(task, panel)
    with strategy_process(image, root, panel, deadline, task.strategy_step_seconds, allocation_start=bounds[0]) as decide:
        options = dict(signals=rankings, holding_list=holding_list, rebalance_every=task.rebalance_sessions,
                       minimum_weight=task.holding_list.minimum_weight if task.holding_list else 0.)
        result = portfolio.score(decide, panel, bounds, task.portfolio, session.confirmed_open_halt,
                                 **options, output=output, monitor=monitor)
    from .controls import allocation_benchmark
    def benchmark(day, state, constraints, signals):
        return allocation_benchmark(state, constraints, signals, task.ranking, options["minimum_weight"])
    baseline = portfolio.score(benchmark, panel, bounds, task.portfolio, session.confirmed_open_halt,
                               **options, monitor=AllocationMonitor(task, panel))
    result["benchmark_utility"] = baseline["portfolio_utility"]
    return result


def score_trial(task, session, bundle, image, deadline):
    start, end = task.validation
    deadline = min(deadline, time.monotonic() + task.grading_seconds)
    quarters = []
    for period in pd.period_range(start, end, freq="Q"):
        bounds = max(start, period.start_time.date()), min(end, period.end_time.date())
        contract = task.model_copy(update={"validation": bounds})
        metrics = score_portfolio(contract, session, bundle, image, "validation", deadline=deadline)
        quarters.append({"quarter": str(period), **metrics})
    return {"portfolio_utility": fmean(q["portfolio_utility"] for q in quarters),
            "raw_utility": fmean(q["raw_utility"] for q in quarters), "quarters": quarters}


