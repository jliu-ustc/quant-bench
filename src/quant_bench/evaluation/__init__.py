from . import portfolio
from .factor import formula
from .metrics import factor_metrics, open_to_open_returns


def evaluate(task, session, source, stage):
    if task.kind == "prediction":
        raise ValueError("prediction tasks require a frozen inference bundle")
    panel = session.history(stage)
    bounds = getattr(task, stage)
    if task.kind == "portfolio":
        return portfolio.score(source, panel, bounds, task.portfolio, session.confirmed_open_halt)
    scores = formula(source, panel)
    labels = open_to_open_returns(panel, bounds)
    return factor_metrics(scores.reindex_like(labels), labels)
