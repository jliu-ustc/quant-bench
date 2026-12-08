"""Score an immutable inference bundle, advancing its market history one day at a time."""
import asyncio
import json
import math
import time
from pathlib import Path

import pandas as pd

from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.policy import FIELDS
from quant_bench.research.runtime import container
from .metrics import open_to_open_returns, rank_metrics


def batches(panel, bounds, features=None):
    close = panel.close.unstack("symbol").sort_index()
    truth = open_to_open_returns(panel, bounds)
    if not truth.notna().any().any():
        raise DataUnavailable("no valid T+1 to T+2 opening returns in evaluation period")
    # Determine requests from day-t availability; future opens are private.
    visible = panel[list(FIELDS)] if features is None else features
    visible = visible.loc[panel.close.dropna().index]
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


async def infer(name, panel, bounds, features=None):
    driver = Path(__file__).parents[1] / "research/infer.py"
    proc = await asyncio.create_subprocess_exec(
        "docker","exec","-i",name,"python","-I","-u","-c",driver.read_text(),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    predictions, targets = {}, {}
    try:
        for day, request, target in batches(panel, bounds, features):
            proc.stdin.write(json.dumps(request, allow_nan=False).encode() + b"\n")
            await proc.stdin.drain()
            line = await asyncio.wait_for(proc.stdout.readline(), 25)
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
    metrics = rank_metrics(pred, truth, allow_undefined=True)
    mse = float(((pred-truth)**2).stack().mean())
    bps_per_unit = 10_000
    mse_bps2 = mse * bps_per_unit**2
    if not math.isfinite(mse_bps2):
        raise CandidateError("non-finite prediction metric")
    metrics.update(mse=mse, mse_bps2=mse_bps2, rmse_bps=math.sqrt(mse) * bps_per_unit)
    return metrics


def score_bundle(task, session, bundle, image, stage, timeout, *, deadline=None):
    panel = session.history(stage)
    features = session.prediction_features(stage) if task.feature_library else None
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("research time exhausted")
    with container(image, timeout, [(bundle, "/bundle")]) as name:
        try:
            return asyncio.run(asyncio.wait_for(infer(name, panel, getattr(task,stage), features),timeout))
        except TimeoutError as exc:
            raise CandidateError("prediction time limit exceeded") from exc
