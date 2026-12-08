"""Deterministic single-expression baselines. Fit on train, select on validation, test once."""
import argparse
from pathlib import Path
import random

import numpy as np
import yaml
from qlib.contrib.data.loader import Alpha158DL

from quant_bench.contracts import Task
from quant_bench.data.session import Session, member_rows
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.evaluation.factor import factor_bars, formula
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation.mining import MiningStage, rules_digest, validate_expression
from quant_bench.harbor import store_json
from quant_bench.walk_forward import aggregate, expand

METHODS = ("alpha158", "grid", "gp", "ridge")
SEED = 1207


def alpha158():
    return list(Alpha158DL.get_feature_config()[0])


def grid():
    for n in (1, 2, 3, 5, 8, 10, 15, 20, 40, 60):
        yield f"1-$close/Ref($close,{n})"
        yield f"$close/Ref($close,{n})-1"
        yield f"Mean($open/$close-1,{n})"
        yield f"Mean(($high-$low)/$close,{n})"
        if n > 1:
            yield f"-Std($close/Ref($close,1)-1,{n})"
            yield f"$volume/(Mean($volume,{n})+1)"
            yield f"($close-Min($low,{n}))/(Max($high,{n})-Min($low,{n})+1e-6)"


def genetic_programming(fitness, *, seed=SEED):
    """Elitism, subtree crossover and mutation of a bounded formula tree."""
    rng = random.Random(seed)
    atoms = list(grid())
    population = rng.sample(atoms, 16)
    archive = {}
    for generation in range(4):
        archive.update((expr, fitness(expr)) for expr in population)
        if generation == 3:
            break
        parents = sorted(archive, key=lambda expr: (-archive[expr], expr))[:6]
        children = {}
        for _ in range(200):
            left, right = rng.sample(parents, 2)
            if rng.random() < .45:
                right = rng.choice(atoms)
            child = f"({left}){rng.choice('+-*')}({right})"
            if rng.random() < .35:
                child = f"{rng.choice(['Mean','Rank','Delta'])}({child},{rng.choice([3,5,10,20])})"
            if len(child) <= 512 and child not in archive:
                children[child] = None
            if len(children) == 16:
                break
        population = list(children)
    return list(archive)


RIDGE_FEATURES = ("$open/$close-1", "$close/Ref($close,5)-1", "$close/Ref($close,20)-1",
                  "($high-$low)/$close", "Std($close/Ref($close,1),10)",
                  "$volume/(Mean($volume,20)+1)", "$open/Ref($close,1)-1",
                  "Mean($close/$open-1,5)")


def ridge(bars, labels):
    """Fit a standardized ridge path. A constant intercept cannot affect ranks."""
    x = np.column_stack([formula(s, bars).reindex_like(labels).to_numpy(dtype=float).ravel()
                         for s in RIDGE_FEATURES])
    y = labels.to_numpy(dtype=float).ravel()
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    if ok.sum() <= x.shape[1]:
        raise ValueError("insufficient finite training rows for ridge")
    x, y = x[ok], y[ok]
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = (x - x.mean(axis=0)) / scale
    y = y - y.mean()
    gram, rhs = x.T @ x / len(y), x.T @ y / len(y)
    for alpha in (1e-5, 1e-4, .001, .01, .1, 1., 10., 100.):
        beta = np.linalg.solve(gram + alpha * np.eye(len(scale)), rhs) / scale
        if not np.any(beta):
            continue
        beta /= np.abs(beta).max()
        yield "+".join(f"({w:.8g})*({s})" for w, s in zip(beta, RIDGE_FEATURES, strict=True))


def train_ic(frame, labels):
    """Mean of daily signed Spearman correlations on exactly the paired observations."""
    x = frame.reindex_like(labels).where(labels.notna())
    y = labels.where(x.notna())
    a, b = x.rank(axis=1), y.rank(axis=1)
    a = a.sub(a.mean(axis=1), axis=0)
    b = b.sub(b.mean(axis=1), axis=0)
    norm = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
    daily = (a*b).sum(axis=1) / norm.where(norm > 0)
    if daily.notna().sum() < .9 * len(labels):
        return -np.inf
    return float(daily.mean())


def shortlist(bars, labels, methods=METHODS, budget=5):
    scores = {}
    def fitness(expr):
        if expr not in scores:
            validate_expression(expr)
            scores[expr] = train_ic(formula(expr, bars), labels)
        return scores[expr]

    candidates = {"alpha158": alpha158, "grid": grid,
                  "gp": lambda: genetic_programming(fitness), "ridge": lambda: ridge(bars, labels)}
    result = {}
    for method in methods:
        pool = list(dict.fromkeys(candidates[method]()))
        ranked = sorted(pool, key=lambda s: (-fitness(s), s))
        top = [dict(source=s, train_ic=scores[s]) for s in ranked if np.isfinite(scores[s])][:budget]
        result[method] = dict(searched=len(pool), shortlist=top)
        print(method, len(pool), "train candidates,", len(top), "shortlisted", flush=True)
    return result


def select(shortlisted, score):
    """No test callbacks or test inputs are available in this step."""
    for method in shortlisted.values():
        for entry in method["shortlist"]:
            entry["validation"] = score(entry["source"])
        valid = [r for r in method["shortlist"] if r["validation"] is not None]
        winner = max(valid, key=lambda r: r["validation"], default=None)
        method["selected"] = winner["source"] if winner else None


def evaluate_fold(task, store, methods=METHODS):
    session = Session(task, None, lambda *a, **kw: None, snapshot_store=store)
    bars = session.partition("train")
    labels = open_to_open_returns(bars, task.train, horizon=task.horizon)
    # Match the agent's training table, including its labels for departing members.
    train = factor_bars(member_rows(bars))
    results = shortlist(train, labels, methods, min(5, task.max_trials))
    metric = task.primary_metric
    validation = MiningStage(task, session, "validation")
    select(results, lambda expr: validation.score(formula(expr, validation.panel))[metric])
    del validation
    # Only the frozen winners can consume hidden data.
    test = MiningStage(task, session, "test")
    for record in results.values():
        expr = record["selected"]
        record["metrics"] = test.score(formula(expr, test.panel)) if expr else {}
        record["score"] = record["metrics"].get(metric)
    return dict(task_id=task.id, primary_metric=metric, snapshot_sha256=store.snapshot_sha256,
                wfo_penalty=task.mining_rules.penalty,
                rules_sha256=rules_digest(task), horizon=task.horizon, seed=SEED,
                windows={k: list(map(str, getattr(task, k))) for k in ("train", "validation", "test")},
                methods=results)


def summary(folds):
    return aggregate([dict(task_id=r["task_id"], primary_metric=r["primary_metric"],
                           snapshot_sha256=r["snapshot_sha256"], harness=name, model=None,
                           wfo_penalty=r.get("wfo_penalty"),
                           status="scored" if item["score"] is not None else "no_valid_score",
                           metrics=item["metrics"])
                      for r in folds for name, item in r["methods"].items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("run.yaml"))
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--fold", type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    task = Task.load(args.task)
    if not task.mining_rules or task.walk_forward_fold or args.fixed and args.fold:
        parser.error("provide a base mining YAML and choose either fixed or rolling evaluation")
    config = yaml.safe_load(args.config.read_text())
    snapshot = args.config.resolve().parent / config["snapshots"][task.market]
    folds = []
    with LocalSnapshotStore(snapshot) as store:
        for t in expand(task, fixed=args.fixed):
            if args.fold is not None and args.fold != t.walk_forward_fold:
                continue
            print(t.id, flush=True)
            folds.append(evaluate_fold(t, store, tuple(dict.fromkeys(args.methods))))
            store_json(args.output, dict(folds=folds, walk_forward=summary(folds)))


if __name__ == "__main__":
    main()
