"""Graded end-to-end research. Execution dates and realized-label dates are separate clocks."""
import copy
from contextvars import ContextVar
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd

from ..contracts import AllocationRules, CandidateError
from ..report import fingerprint
from ..research.runtime import container
from . import allocation_controls, pipeline, portfolio
from .allocation_signals import fixed_signals, signal_version
from .factor import factor_bars
from .metrics import open_to_open_returns
from .prediction import prediction_metrics
from .strategy import remaining, strategy_process


strict_replays = ContextVar("strict_end_to_end_replays", default=False)


def rules_digest(task, *, archived=False):
    root = Path(__file__).parents[1]
    files = ("evaluation/end_to_end.py", "evaluation/pipeline.py", "evaluation/prediction.py",
             "evaluation/portfolio.py", "evaluation/strategy.py", "evaluation/market_fills.py",
             "evaluation/allocation_controls.py", "evaluation/library_metrics.py",
             "research/history.py", "research/infer.py", "research/allocate.py")
    sources = {f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}
    if archived:
        from .legacy_end_to_end_hash import previous_source
        key = "evaluation/end_to_end.py"
        sources[key] = previous_source(sources[key])
    return fingerprint(dict(version=task.evaluator_version, level=task.end_to_end_level,
                            market=task.market, horizon=task.horizon, reference=signal_version(),
                            trading=task.portfolio.model_dump(),
                            library=task.feature_library.digest if task.feature_library else None,
                            sources=sources))


def inputs(session, stage):
    panel = session.history(stage)
    bars = factor_bars(panel).astype("float32")
    if not session.task.feature_library:
        return bars
    if stage not in session.feature_panels:
        def compute():
            return bars.join(session.task.feature_library.compute(panel)).astype("float32")
        cache = os.environ.get("QUANT_BENCH_END_TO_END_CACHE")
        if cache and session.snapshot_store is not None:
            task = session.task
            key = fingerprint(dict(source=signal_version(), snapshot=session.snapshot_store.snapshot_sha256,
                                   market=task.market, universe=task.universe, train=str(task.train),
                                   period=str(getattr(task,stage)), library=task.feature_library.digest))
            folder = Path(cache)
            folder.mkdir(parents=True,exist_ok=True)
            path = folder/(key+".parquet")
            with (folder/(key+".lock")).open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not path.is_file():
                    with tempfile.NamedTemporaryFile(dir=folder,suffix=".parquet") as tmp:
                        compute().to_parquet(tmp.name)
                        os.link(tmp.name,path)
            session.feature_panels[stage] = pd.read_parquet(path)
        else:
            session.feature_panels[stage] = compute()
    return session.feature_panels[stage]


def decision_stream(panel, bounds, features):
    members = panel.in_universe.unstack("symbol").sort_index()
    days = members.loc[str(bounds[0]):str(bounds[1])].index
    calendar = members.index
    first = max(0, calendar.get_loc(days[0])-59)
    mask = panel.in_universe & (panel.index.get_level_values("date") >= calendar[first])
    rows = features.loc[mask].swaplevel().sort_index()
    last = 0
    # On the final open the ledger marks existing positions. There is no new holding period.
    for day in days[:-2]:
        lo = calendar[max(0,calendar.get_loc(day)-59)]
        start, end = rows.index.slice_locs((lo,), (day,))
        block = rows.iloc[max(last,start):end]
        last = end
        symbols = members.columns[members.loc[day]].tolist()
        request = dict(as_of=str(day.date()), symbols=symbols, since=str(lo.date()), cols=list(rows),
                       ids=block.index.get_level_values("symbol").tolist(),
                       dates=block.index.get_level_values("date").strftime("%Y-%m-%d").tolist())
        yield day, request, block.to_numpy(dtype="<f4").tobytes()


def predictions(task, panel, bounds, features, bundle, image, deadline):
    scripts = Path(__file__).parents[1]/"research"
    driver = "\n".join((scripts/f).read_text() for f in ("history.py", "infer.py"))
    result = {}
    with container(image, remaining(deadline), [(bundle, "/bundle")]) as name:
        parent, child = socket.socketpair()
        with parent, child, parent.makefile("rb") as replies:
            proc = subprocess.Popen(["docker","exec","-i",name,"python","-I","-u","-c",driver],
                                    stdin=child, stdout=child, stderr=subprocess.DEVNULL)
            child.close()
            try:
                for day, request, payload in decision_stream(panel,bounds,features):
                    end = min(deadline, time.monotonic()+task.model_step_seconds)
                    parent.settimeout(remaining(end))
                    parent.sendall(json.dumps(request,allow_nan=False).encode()+b"\n")
                    parent.settimeout(remaining(end))
                    parent.sendall(payload)
                    parent.settimeout(remaining(end))
                    reply = replies.readline(1 << 20)
                    if not reply.endswith(b"\n"):
                        raise CandidateError(f"predict failed on {day.date()}")
                    scores = json.loads(reply)
                    if (not isinstance(scores,dict) or set(scores) != set(request["symbols"]) or
                            not all(type(v) in (int,float) and math.isfinite(v) for v in scores.values())):
                        raise CandidateError("predict must return every member with a finite score")
                    result[day] = scores
            except (TimeoutError, OSError, ValueError) as exc:
                if isinstance(exc,CandidateError):
                    raise
                raise CandidateError("prediction time limit or invalid response") from exc
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
    return pd.DataFrame.from_dict(result,orient="index")


class Utility:
    def constraints(self, day, state, rules):
        return rules

    def observe(self, known_day, execution_day, holdings, cash):
        pass

    def result(self, nav, output):
        daily = np.diff(nav)/np.asarray(nav[:-1])
        return dict(portfolio_utility=float(252*(daily.mean()-2*daily.var(ddof=1))),
                    net_return=float(nav[-1]/nav[0]-1))


def reference(session, stage):
    view = copy.copy(session)
    view.task = session.task.model_copy(update={"allocation_rules":AllocationRules(
        rule="allocation-utility-v2", difficulty="medium", signal_model="ridge")})
    return fixed_signals(view,stage)


def replacement_score(allocator, common):
    try:
        return allocator(common)
    except CandidateError as exc:
        if strict_replays.get():
            raise
        return {"status":"invalid_candidate", "portfolio_utility":None, "error":str(exc)}


def score_submission(task, session, root, image, stage, *, component="full", output=None, deadline=None):
    if not task.end_to_end_level:
        return pipeline.score_submission(task,session,root,image,stage,component=component,
                                         output=output,deadline=deadline)
    deadline = min(deadline or float("inf"),time.monotonic()+task.grading_seconds)
    panel = session.history(stage)
    bounds = getattr(task,stage)
    diagnostics = {}
    if component != "portfolio":
        private, diagnostics = pipeline.private_factors(root/"factors.json",panel,bounds,output,deadline,
                                                       horizon=task.horizon)
        if component == "factor":
            return diagnostics
        base = inputs(session,stage)
        if set(private) & set(base):
            raise CandidateError("private factor name collides with a supplied feature")
        pred = predictions(task,panel,bounds,base.join(private),root/"model",image,deadline)
        truth = open_to_open_returns(panel,bounds,horizon=task.horizon)
        diagnostics["model"] = prediction_metrics(pred.reindex_like(truth),truth)
        diagnostics["prediction_days"] = len(pred)
        diagnostics["last_prediction_date"] = str(pred.index[-1].date())
        if output is not None:
            series = pred.rename_axis(index="date",columns="symbol").stack().rename("pred_return")
            series.reset_index().to_parquet(output/"signals.parquet",index=False)
        if component == "prediction":
            return diagnostics
    dates = panel.index.get_level_values("date").unique().sort_values()
    first = dates.searchsorted(pd.Timestamp(bounds[0]))
    warm = panel.loc[panel.index.get_level_values("date") >= dates[max(0,first-59)]]
    vwap = factor_bars(warm)[["vwap"]]
    def ledger(signals, decide, dest=None):
        remaining(deadline)
        return portfolio.score(None,panel,bounds,task.portfolio,session.confirmed_open_halt,
                               signals=signals,strategy=decide,output=dest,monitor=Utility())
    def candidate(signals,dest=None):
        with strategy_process(image,root/"portfolio",warm,deadline,task.strategy_step_seconds,
                              features=vwap) as decide:
            return ledger(signals,decide,dest)
    def fixed(method,signals):
        def decide(day,state,rules,forecasts):
            return allocation_controls.allocate(method,day,None,state,rules,forecasts)
        return ledger(signals,decide)
    if component == "portfolio":
        return candidate(reference(session,stage),output)
    actual = candidate(pred,output)
    if stage == "test":
        common = reference(session,stage)
        replays = {"reference_reference":fixed("rank",common),
                   "candidate_reference":fixed("rank",pred),
                   "reference_candidate":replacement_score(candidate,common), "candidate_candidate":actual.copy()}
        actual["replays"] = replays
        benchmark = fixed("equal",common)
        actual["equal_weight_return"] = benchmark["net_return"]
        actual["active_return"] = actual["net_return"] - benchmark["net_return"]
    return {**actual,**diagnostics}

