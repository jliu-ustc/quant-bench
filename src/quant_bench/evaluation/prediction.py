"""Score an immutable inference bundle, advancing its market history one day at a time."""
import asyncio
import json
import math
import time
from pathlib import Path

import pandas as pd

from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.policy import FIELDS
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


async def infer(name, panel, bounds, features=None, *, horizon=1, step_seconds=25, rolling=False):
    scripts = Path(__file__).parents[1] / "research"
    driver = (scripts / "history.py").read_text() + "\n" + (scripts / "infer.py").read_text()
    proc = await asyncio.create_subprocess_exec(
        "docker","exec","-i",name,"python","-I","-u","-c",driver,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    predictions, targets = {}, {}
    try:
        from .forecast import stream
        it = stream(panel, bounds, features, horizon) if rolling else (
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
                      rolling=bool(task.prediction_level)), timeout))
        except TimeoutError as exc:
            raise CandidateError("prediction time limit exceeded") from exc

    if task.prediction_level:
        from .forecast import evaluate, ridge_predictions
        elapsed = time.monotonic() - started
        metrics = evaluate(task, stage, pred, truth, ridge_predictions(session, features, truth))
        session.event("prediction_inference", stage=stage, seconds=elapsed, days=len(truth))
    else:
        metrics = prediction_metrics(pred, truth)
    if output is not None:
        rows = pred.rename_axis(index="date", columns="symbol").stack().dropna().rename("pred_return")
        rows.reset_index().to_parquet(output / "signals.parquet", index=False)
    return (metrics, pred) if return_signals else metrics
