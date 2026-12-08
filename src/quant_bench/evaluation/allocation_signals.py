"""Full-pool ridge forecasts. Public research history is walk-forward; scoring uses the frozen train fit."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..report import fingerprint
from quant_bench.templates.ridge_template import fit
from .metrics import open_to_open_returns


@lru_cache(maxsize=1)
def signal_version():
    root = Path(__file__).parents[1]
    paths = ("evaluation/allocation_signals.py", "templates/ridge_template.py", "evaluation/alpha158.py",
             "evaluation/factor.py", "evaluation/metrics.py", "evaluation/qlib_data.py", "data/session.py")
    return fingerprint([(path, hashlib.sha256((root / path).read_bytes()).hexdigest()) for path in paths])


def cache_path(session, stage):
    task = session.task
    if session.snapshot_store is None:
        raise ValueError("graded allocation requires a frozen market snapshot")
    key = fingerprint(dict(version=signal_version(), snapshot=session.snapshot_store.snapshot_sha256,
                           universe=task.universe, market=task.market, train=list(map(str, task.train)),
                           bounds=list(map(str, getattr(task, stage))), horizon=task.horizon, stage=stage,
                           model=task.allocation_rules.signal_model))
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


def build(session, stage, features=None):
    from .alpha158 import factors
    from .factor import factor_bars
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
                    predictions.loc[group.index] = _predict(group, prior, columns, task.allocation_rules.signal_model)
        else:
            predictions = pd.Series(_predict(target, train, columns, task.allocation_rules.signal_model),
                                    index=target.index, name="signal")
    return predictions.unstack("symbol")


def fixed_signals(session, stage, *, features=None):
    path = cache_path(session, stage)
    if not path.exists():
        values = build(session, stage, features)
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
    session.event("source", interface="fixed_allocation_signals",
                  params={"stage":stage,"horizon":session.task.horizon}, rows=int(present.sum().sum()), sha256=digest)
    return values

