"""Offline paired ablations for an already frozen end-to-end run."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..data.session import Session
from ..data.snapshot.store import LocalSnapshotStore
from ..grading import grade_run, load_grading_task, read
from . import portfolio
from .baselines import equal_weight
from .factor import formula
from .metrics import member_values, open_to_open_returns
from .prediction import prediction_metrics
from .strategy import strategy_process


def ridge_signals(panel, entries, train, test, *, horizon=1):
    """Fit once on matured training returns, then apply fixed coefficients pointwise."""
    columns = [formula(item["source"], panel).stack().rename(item["name"]) for item in entries]
    x = pd.concat(columns, axis=1).replace([np.inf, -np.inf], np.nan)
    y = open_to_open_returns(panel, train, horizon=horizon).stack().dropna()
    training = x.reindex(y.index)
    mean = training.mean()
    scale = training.std().replace(0, np.nan)
    z = ((x - mean) / scale).fillna(0)
    a = z.reindex(y.index, fill_value=0).to_numpy()
    beta = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (y - y.mean()).to_numpy())
    truth = open_to_open_returns(panel, test, horizon=horizon)
    return member_values(panel, ((z @ beta) + y.mean()).unstack().reindex_like(truth))


def compare_controls(task, session, bundle, image, original, output):
    panel = session.history("test")
    truth = open_to_open_returns(panel, task.test, horizon=task.horizon)
    personal = read(bundle / "factors.json")["factors"]
    seeds = read(Path(__file__).parents[1] / "factor_seeds.json")
    result = {}
    for name, factors in (("fixed_factors", seeds), ("fixed_model", personal), ("equal_weight", None)):
        dest = output / name
        dest.mkdir()
        if factors is None:
            metrics = portfolio.score(None, panel, task.test, task.portfolio, session.confirmed_open_halt,
                                      strategy=equal_weight, signals=original, output=dest)
        else:
            limit = time.monotonic() + task.grading_seconds
            signals = ridge_signals(panel, factors, task.train, task.test, horizon=task.horizon)
            signals.stack().dropna().rename("pred_return").reset_index().to_parquet(dest / "signals.parquet", index=False)
            with strategy_process(image, bundle / "portfolio", panel, limit, task.strategy_step_seconds) as decide:
                metrics = portfolio.score(None, panel, task.test, task.portfolio, session.confirmed_open_halt,
                                          strategy=decide, signals=signals, output=dest)
            metrics["model"] = prediction_metrics(signals, truth)
        result[name] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("task", "frozen-run", "snapshot", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    task = load_grading_task(args.task, args.frozen_run)
    if task.kind != "end_to_end":
        parser.error("select an end_to_end task")
    if args.output.exists():
        parser.error("use a new output directory")
    base = args.output / "original"
    with LocalSnapshotStore(args.snapshot) as store:
        run_controls(args, task, base, store)


def run_controls(args, task, base, store):
    result = grade_run(task, args.frozen_run, base, None, snapshot_store=store)
    if result["scoring_status"] != "scored":
        raise ValueError("frozen submission did not score")
    frozen = read(args.frozen_run / "submissions/final.json")
    original = pd.read_parquet(base / "signals.parquet").pivot(index="date", columns="symbol", values="pred_return")
    session = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
    arms = compare_controls(task, session, args.frozen_run / frozen["bundle"], frozen["image"], original, args.output)
    arms["original"] = result["metrics"]
    (args.output / "controls.json").write_text(json.dumps(arms, indent=2, allow_nan=False) + "\n")
    print({k: v["sr"] for k, v in arms.items()})


if __name__ == "__main__":
    main()
