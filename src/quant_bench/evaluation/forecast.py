"""Versioned transfer evaluation. Only the host knows the groups and target returns."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import CandidateError
from ..data.session import member_rows
from quant_bench.templates.ridge_template import fit
from ..report import fingerprint
from .metrics import open_to_open_returns, member_values

SEED = "quant-bench-stock-transfer-1207"
WINDOW = 60


def cohort(symbol):
    key = hashlib.sha256(f"{SEED}/{symbol}".encode()).digest()
    bucket = int.from_bytes(key[:8], "big") % 100
    return "train" if bucket < 70 else "validation" if bucket < 80 else "test"


def rules_digest(task):
    root = Path(__file__).parents[1]
    files = ("evaluation/forecast.py", "evaluation/prediction.py", "evaluation/alpha158.py",
             "evaluation/factor.py", "evaluation/metrics.py", "templates/ridge_template.py",
             "evaluation/drivers/infer.py", "evaluation/drivers/history.py", "data/session.py")
    return fingerprint(dict(level=task.prediction_level, horizon=task.horizon,
                            library=task.feature_library.digest,
                            sources=[(root / f).read_text() for f in files]))


def stream(panel, bounds, features, horizon):
    """Send only new rows, including at most 59 trailing sessions on the first call."""
    close = member_values(panel, panel.close.unstack("symbol").sort_index())
    truth = open_to_open_returns(panel, bounds, horizon=horizon)
    dates = close.index
    first = max(0, dates.get_loc(truth.index[0]) - WINDOW + 1)
    selected = panel.in_universe & panel.close.notna() & (panel.index.get_level_values("date") >= dates[first])
    rows = features.loc[selected].swaplevel().sort_index()
    last = 0
    for day in truth.index:
        symbols = close.loc[day].dropna().index.tolist()
        if not symbols:
            continue
        pos = dates.get_loc(day)
        lo = dates[max(0, pos - WINDOW + 1)]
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
    from .prediction import prediction_metrics
    def group(allowed):
        cols = [s for s in truth if allowed is None or cohort(s) == allowed]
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
