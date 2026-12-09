"""Versioned transfer evaluation. Only the host knows the groups and target returns."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import CandidateError, PredictionRules
from ..data.session import member_rows
from quant_bench.templates.ridge_template import fit
from ..report import fingerprint
from .metrics import open_to_open_returns, member_values

DEFAULT_RULES = PredictionRules()
WINDOW = 60


def cohort(symbol, *, seed=DEFAULT_RULES.cohort_seed, splits=DEFAULT_RULES.cohort_splits):
    key = hashlib.sha256(f"{seed}/{symbol}".encode()).digest()
    bucket = int.from_bytes(key[:8], "big") % 100
    return "train" if bucket < splits[0] else "validation" if bucket < splits[1] else "test"


def task_cohort(task, symbol):
    rules = getattr(task, "prediction_rules", None) or DEFAULT_RULES
    return cohort(symbol, seed=rules.cohort_seed, splits=rules.cohort_splits)


def rules_digest(task):
    root = Path(__file__).parents[1]
    files = ("evaluation/prediction.py", "evaluation/factor/expressions.py", "evaluation/metrics.py", "templates/ridge_template.py",
             "evaluation/drivers/infer.py", "evaluation/drivers/history.py", "data/session.py")
    return fingerprint(dict(level=task.prediction_level, rules=getattr(task, "prediction_rules", None).model_dump() if getattr(task, "prediction_rules", None) else None, horizon=task.horizon,
                            library=task.feature_library.digest,
                            sources=[(root / f).read_text() for f in files]))


def stream(panel, bounds, features, horizon, *, window=WINDOW):
    """Send only new rows, including at most 59 trailing sessions on the first call."""
    close = member_values(panel, panel.close.unstack("symbol").sort_index())
    truth = open_to_open_returns(panel, bounds, horizon=horizon)
    dates = close.index
    first = max(0, dates.get_loc(truth.index[0]) - window + 1)
    selected = panel.in_universe & panel.close.notna() & (panel.index.get_level_values("date") >= dates[first])
    rows = features.loc[selected].swaplevel().sort_index()
    last = 0
    for day in truth.index:
        symbols = close.loc[day].dropna().index.tolist()
        if not symbols:
            continue
        pos = dates.get_loc(day)
        lo = dates[max(0, pos - window + 1)]
        start, end = rows.index.slice_locs((lo,), (day,))
        block = rows.iloc[max(start, last):end]
        last = end
        request = dict(as_of=str(day.date()), symbols=symbols, since=str(lo.date()),
                       cols=list(rows), ids=block.index.get_level_values("symbol").tolist(),
                       dates=block.index.get_level_values("date").strftime("%Y-%m-%d").tolist())
        yield day, request, truth.loc[day], block.to_numpy(dtype="<f4").tobytes()


def train_table(session):
    bars = session.partition("train")
    features = session.prediction_features("train")
    frame = features.loc[member_rows(bars).index].swaplevel().sort_index()
    y = open_to_open_returns(bars, session.task.train, horizon=session.task.horizon)
    frame["y"] = y.rename_axis(index="date", columns="symbol").stack().reindex(frame.index)
    return frame


def ridge_predictions(session, features, truth):
    if not hasattr(session, "_forecast_ridge"):
        df = train_table(session)
        session._forecast_ridge = fit(df.iloc[i:i+8192] for i in range(0, len(df), 8192))
    model = session._forecast_ridge
    mask = features.index.get_level_values("date").isin(truth.index)
    block = features.loc[mask, model["cols"]]
    x = block.to_numpy(dtype="float64", copy=True)
    x[~np.isfinite(x)] = 0.
    return pd.Series(x @ model["coef"] + model["bias"], index=block.index).unstack("symbol").reindex_like(truth)


def evaluate(task, stage, pred, truth, ridge):
    def group(allowed):
        cols = [s for s in truth if allowed is None or task_cohort(task, s) == allowed]
        y = truth[cols]
        eligible = (y.count(axis=1) >= 3) & (y.nunique(axis=1) > 1)
        actual = pred.reindex_like(y)
        if not eligible.any() or (actual.isna() & y.notna()).any().any():
            raise CandidateError("insufficient prediction coverage")
        stats = prediction_metrics(actual, y)
        if stats["valid_days"] * 100 < 90 * int(eligible.sum()):
            raise CandidateError("valid rank coverage below 90%")
        daily = actual.where(y.notna()).rank(axis=1).corrwith(y.rank(axis=1), axis=1).dropna()
        ref = prediction_metrics(ridge.reindex_like(y), y)["rank_ic"]
        stats.update(positive_ic_rate=float((daily > 0).mean()), eligible_days=int(eligible.sum()),
                     ridge_rank_ic=ref, delta_rank_ic=stats["rank_ic"]-ref if ref is not None else None)
        return stats
    hard = task.prediction_level == "hard"
    result = group(stage if hard else None)
    if hard:
        seen = group("train")
        result.update(seen=seen, unseen_rank_ic=result["rank_ic"],
                      generalization_gap=seen["rank_ic"] - result["rank_ic"])
    return result


# === Daily causal bundle inference ===
"""Score an immutable inference bundle, advancing its market history one day at a time."""
import asyncio
import json
import math
import time
from pathlib import Path

import pandas as pd

from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.session import FIELDS
from quant_bench.data.session import member_rows
from quant_bench.research.runtime import container
from .metrics import member_values, open_to_open_returns, rank_metrics


def batches(panel, bounds, features=None, *, horizon=1):
    close = member_values(panel, panel.close.unstack("symbol").sort_index())
    truth = open_to_open_returns(panel, bounds, horizon=horizon)
    if not truth.notna().any().any():
        raise DataUnavailable(f"no valid T+1 to T+{horizon+1} opening returns in evaluation period")
    # Determine requests from day-t availability; future opens are private.
    visible = panel[list(FIELDS)] if features is None else features
    visible = visible.loc[member_rows(panel).close.dropna().index]
    groups = iter(visible.reset_index().sort_values(["date", "symbol"]).groupby("date"))
    day_group = next(groups, None)
    pending = []
    for day in truth.index:
        while day_group is not None and day_group[0] <= day:
            stamp, frame = day_group
            frame = frame.assign(date=stamp.date().isoformat())
            frame = frame.astype(object).where(frame.notna(), None)
            pending.extend(frame.to_dict("records"))
            day_group = next(groups, None)
        symbols = close.loc[day].dropna().index.tolist()
        if symbols:
            yield day, {"as_of":day.date().isoformat(), "symbols":symbols, "rows":pending}, truth.loc[day]
            pending = []


async def infer(name, panel, bounds, features=None, *, horizon=1, step_seconds=25, rolling=False, window=WINDOW):
    scripts = Path(__file__).parent / "drivers"
    driver = (scripts / "history.py").read_text() + "\n" + (scripts / "infer.py").read_text()
    proc = await asyncio.create_subprocess_exec(
        "docker","exec","-i",name,"python","-I","-u","-c",driver,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    predictions, targets = {}, {}
    try:
        it = stream(panel, bounds, features, horizon, window=window) if rolling else (
            (*batch, b"") for batch in batches(panel, bounds, features, horizon=horizon))
        for day, request, target, payload in it:
            proc.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
            if payload:
                proc.stdin.write(payload)
            await proc.stdin.drain()
            line = await asyncio.wait_for(proc.stdout.readline(), step_seconds)
            if not line:
                code = await proc.wait()
                if code in (125,126,127):
                    raise RuntimeError("inference container unavailable")
                raise CandidateError("predict failed to load or return finite predictions for all requested symbols")
            result = json.loads(line)
            if not isinstance(result,dict) or set(result) != set(request["symbols"]) or not all(
                    type(v) in (int,float) and math.isfinite(v) for v in result.values()):
                raise CandidateError("invalid prediction output")
            predictions[day] = result
            targets[day] = target
        proc.stdin.close()
        if await proc.wait() != 0:
            raise CandidateError("prediction process failed")
    except CandidateError:
        raise
    except (ValueError, OverflowError, BrokenPipeError, ConnectionResetError) as exc:
        raise CandidateError("invalid prediction output") from exc
    finally:
        if proc.returncode is None:
            proc.kill()
            while await proc.stdout.read(65536):
                pass
            await proc.wait()
    pred = pd.DataFrame.from_dict(predictions, orient="index")
    truth = pd.DataFrame(targets).T
    return pred, truth


def prediction_metrics(pred, truth):
    metrics = rank_metrics(pred, truth, allow_undefined=True)
    mse = float(((pred-truth)**2).stack().mean())
    bps_per_unit = 10_000
    mse_bps2 = mse * bps_per_unit**2
    if not math.isfinite(mse_bps2):
        raise CandidateError("non-finite prediction metric")
    metrics.update(mse=mse, mse_bps2=mse_bps2, rmse_bps=math.sqrt(mse) * bps_per_unit)
    return metrics


def score_bundle(task, session, bundle, image, stage, timeout, *, deadline=None, features=None, output=None, return_signals=False):
    panel = session.history(stage)
    if features is None and task.feature_library:
        features = session.prediction_features(stage)
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("research time exhausted")
    started = time.monotonic()
    with container(image, timeout, [(bundle, "/bundle")]) as name:
        try:
            pred, truth = asyncio.run(asyncio.wait_for(
                infer(name, panel, getattr(task, stage), features, horizon=task.horizon,
                      step_seconds=task.model_step_seconds if task.version == 2 else 25,
                      rolling=bool(task.prediction_level), window=(getattr(task, "prediction_rules", None).rolling_window if getattr(task, "prediction_rules", None) else WINDOW)), timeout))
        except TimeoutError as exc:
            raise CandidateError("prediction time limit exceeded") from exc

    if task.prediction_level:
        elapsed = time.monotonic() - started
        metrics = evaluate(task, stage, pred, truth, ridge_predictions(session, features, truth))
        session.event("prediction_inference", stage=stage, seconds=elapsed, days=len(truth))
    else:
        metrics = prediction_metrics(pred, truth)
    if output is not None:
        rows = pred.rename_axis(index="date", columns="symbol").stack().dropna().rename("pred_return")
        rows.reset_index().to_parquet(output / "signals.parquet", index=False)
    return (metrics, pred) if return_signals else metrics

