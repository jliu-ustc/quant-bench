"""Graded allocation on the ordinary exchange simulator, with risk measured on actual positions."""
import hashlib
import time
from statistics import fmean
from pathlib import Path

import numpy as np
import pandas as pd

from ..report import fingerprint
from quant_bench.evaluation.drivers.portfolio_risk import ANNUAL_SESSIONS, LOOKBACK, MIN_OBS, fit_risk
from .allocation_signals import signal_version


def rules_digest(task):
    root = Path(__file__).parents[1]
    files = ("evaluation/allocation.py", "evaluation/portfolio.py", "evaluation/strategy.py",
             "evaluation/__init__.py", "evaluation/drivers/portfolio_risk.py", "evaluation/drivers/portfolio_driver.py",
             "evaluation/drivers/history.py")
    if task.allocation_rules.rule == "allocation-utility-v2":
        files += ("evaluation/market_fills.py",)
    sources = {f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
    return fingerprint(dict(rule=task.allocation_rules.model_dump(), trading=task.portfolio.model_dump(),
                            horizon=task.horizon, signal=signal_version(), sources=sources))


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
        self.hard = task.allocation_rules.difficulty == "hard"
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
        rules.update(horizon=self.task.horizon, market_dates=hist.dates[window].strftime("%Y-%m-%d").tolist(),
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
        utility = float(ANNUAL_SESSIONS * (returns.mean() - 2 * variance))
        excess = float(frame.excess_pp.sum())
        allowance = self.task.allocation_rules.quarterly_allowance
        passed = not self.hard or excess <= allowance
        if output is not None:
            frame.to_parquet(output/"allocation-risk.parquet", index=False)
        return dict(portfolio_utility=utility if passed else min(0.,utility), raw_utility=utility,
                    risk_qualified=passed, cumulative_excess_pp_days=excess,
                    breach_days=int((frame.excess_pp > 0).sum()), mean_stock_weight=float(frame.stock_weight.mean()))



def score_portfolio(task, session, root, image, stage, *, output=None, deadline):
    from . import portfolio
    from .allocation_signals import fixed_signals
    from .strategy import strategy_process
    panel = session.history(stage)
    bounds = getattr(task, stage)
    monitor = AllocationMonitor(task, panel)
    predictions = fixed_signals(session, stage)
    with strategy_process(image, root, panel, deadline, task.strategy_step_seconds, allocation_start=bounds[0]) as decide:
        return portfolio.score(decide, panel, bounds, task.portfolio, session.confirmed_open_halt,
                                signals=predictions, output=output, monitor=monitor)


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

