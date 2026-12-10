"""Paired strategy-improvement replays and directional, stock-permuted intent tests."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ...contracts import DataUnavailable
from ...report import fingerprint
from ..portfolio import backtest
from ..portfolio.allocation import strategy_process
from .fraction import paired_metrics

MIN_SPREAD = 0.15
OBSERVATIONS = 20


def rules_digest(task):
    root = Path(__file__).resolve().parents[1]
    files = ("diagnosis/momentum.py", "diagnosis/fraction.py", "portfolio/backtest.py", "portfolio/allocation.py",
             "drivers/portfolio_driver.py", "drivers/portfolio_risk.py", "drivers/history.py", "metrics.py")
    return fingerprint(dict(rule=task.diagnosis_rules.model_dump(mode="json"), baseline=task.baseline,
                            trading=task.portfolio.model_dump(mode="json"),
                            code={f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files}))


class Exposure:
    def __init__(self, positive):
        self.positive = np.asarray(positive)
        self.spreads = []

    def constraints(self, day, state, rules):
        return rules

    def observe(self, day, execution_day, holdings, cash):
        nav = cash + holdings.sum()
        self.spreads.append((holdings[self.positive].sum() - holdings[~self.positive].sum()) / nav)

    def result(self, nav, output):
        return {"exposure_spread": float(np.mean(self.spreads[-OBSERVATIONS:]))}


def scenario(names, dates, seed, mirror):
    """Mirror complete price/volume paths between randomly paired identifiers."""
    rng = np.random.default_rng(seed)
    n = len(names) // 2
    length = len(dates)
    permutation = rng.permutation(2 * n)
    order = (permutation + n) % (2 * n) if mirror else permutation
    market = rng.normal(0., .004, (length, 1))
    noise = rng.normal(0., .008, (length, n))
    drift = rng.uniform(.0018, .0030, n)
    returns = np.concatenate([market + noise + drift, market + noise - drift], axis=1)[:, order]
    prices = np.exp(np.cumsum(returns, axis=0)) * 100.
    opening = np.vstack([prices[:1], prices[:-1]])
    volumes = rng.integers(1_000_000, 8_000_000, size=(length, n))
    index = pd.MultiIndex.from_product([names, dates], names=["symbol", "date"])
    bars = pd.DataFrame(dict(close=prices.T.ravel(), open=opening.T.ravel(), raw_open=opening.T.ravel(),
                             high=(1.005*np.maximum(prices, opening)).T.ravel(),
                             low=(.995*np.minimum(prices, opening)).T.ravel(),
                             volume=np.tile(volumes, (1, 2))[:, order].T.ravel(), in_universe=True), index=index)
    return bars, order < n


def replay(task, bundle, image, panel, bounds, deadline, *, halt=None, output=None, monitor=None):
    with strategy_process(image, bundle, panel, deadline, task.strategy_step_seconds,
                          allocation_start=bounds[0]) as decide:
        return backtest.score(decide, panel, bounds, task.portfolio, halt, monitor=monitor, output=output)


def check_intent(task, bundle, image, panel, stage, deadline):
    seeds = (739, 1801) if stage == "validation" else (3499, 9851)
    all_days = panel.index.get_level_values("date").unique().sort_values()
    all_names = sorted(panel.index.get_level_values("symbol").unique())
    spreads = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        count = min(len(all_names) // 2, int(rng.integers(50, 120))) * 2
        if count < 2 or len(all_days) < 200:
            raise DataUnavailable("insufficient history or symbols for momentum intent test")
        offset = int(rng.integers(len(all_days) - 200 + 1))
        dates = all_days[offset:offset + 200]
        names = sorted(rng.choice(all_names, count, replace=False))
        for mirror in (False, True):
            bars, positive = scenario(names, dates, seed, mirror)
            stats = replay(task, bundle, image, bars, (dates[-45].date(), dates[-1].date()), deadline,
                           monitor=Exposure(positive))
            spreads.append(stats["exposure_spread"])
    return all(v >= MIN_SPREAD for v in spreads)


def score_momentum(task, session, submission, image, stage, deadline, output):
    panel = session.history(stage)
    passed = check_intent(task, submission, image, panel, stage, deadline)
    windows = task.diagnosis_rules.windows if stage == "test" else [task.validation]
    pairs = []
    with TemporaryDirectory() as temp:
        reference = Path(temp)
        reference.chmod(0o755)
        strategy = reference / "strategy.py"
        strategy.write_text(task.baseline)
        strategy.chmod(0o444)
        for i, bounds in enumerate(windows, 1):
            dest = output / f"window-{i}" if output else None
            if dest:
                dest.mkdir()
            base = replay(task, reference, image, panel, bounds, deadline, halt=session.confirmed_open_halt)
            if base["sr"] is None or not np.isfinite(base["sr"]):
                raise DataUnavailable("undefined momentum baseline Sharpe")
            result = replay(task, submission, image, panel, bounds, deadline, halt=session.confirmed_open_halt,
                            output=dest)
            delta = None if result["sr"] is None else result["sr"] - base["sr"]
            pairs.append(dict(period=list(map(str, bounds)), baseline=base, candidate=result, delta_sr=delta))
    metrics = paired_metrics(pairs) if stage == "test" else dict(**result, baseline_sr=base["sr"], delta_sr=delta)
    metrics["intent_passed"] = passed
    if not passed:
        metrics["median_delta_sr" if stage == "test" else "delta_sr"] = None
        metrics["ineligibility_reason"] = "momentum intent check failed"
    return metrics
