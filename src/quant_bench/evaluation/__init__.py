from . import portfolio
from .factor import formula
from .metrics import factor_metrics, next_close_returns


def evaluate(task, session, source, stage):
    if task.kind == "prediction":
        raise ValueError("prediction tasks require a frozen inference bundle")
    panel = session.history(stage)
    bounds = getattr(task, stage)
    close = panel.close.unstack("symbol")
    if task.kind == "portfolio":
        # Signals use the full history. Raw quotes already carry the opening
        # reference and corporate actions for each execution date in this stage.
        raw = session.execution_panels[stage].sort_index() if task.research_price == "hfq" else panel
        return portfolio.score(source, raw, bounds, task.portfolio, session.confirmed_open_halt, close)
    scores = formula(source, panel)
    prices = close.loc[str(bounds[0]):str(bounds[1])]
    return factor_metrics(scores.loc[prices.index[:-1]], next_close_returns(prices).iloc[:-1])
