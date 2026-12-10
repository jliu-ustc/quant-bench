from .factor.expressions import formula
from .metrics import factor_metrics, member_values, open_to_open_returns


def evaluate(task, session, source, stage):
    if task.kind == "prediction":
        raise ValueError("prediction tasks require a frozen inference bundle")
    panel = session.history(stage)
    bounds = getattr(task, stage)
    if task.kind == "portfolio":
        raise ValueError("portfolio tasks require a submitted allocation program")
    scores = member_values(panel, formula(source, panel))
    labels = open_to_open_returns(panel, bounds, horizon=task.horizon)
    return factor_metrics(scores.reindex_like(labels), labels)


def score_submission(task, session, root, image, stage, *, component="full", output=None, deadline=None):
    import time
    deadline = min(deadline or float("inf"), time.monotonic() + task.grading_seconds)
    if task.kind == "diagnosis":
        from .diagnosis.audit import score_audit
        return score_audit(task, session, root, image, stage, deadline)
    if task.diagnosis == "momentum":
        from .diagnosis.momentum import score_momentum
        return score_momentum(task, session, root, image, stage, deadline, output)
    if task.kind == "strategy_improvement":
        from .diagnosis.fraction import score_fraction
        return score_fraction(task, session, root, image, stage, deadline, output)
    if task.kind == "prediction":
        from .prediction import score_bundle
        return score_bundle(task, session, root, image, stage, task.grading_seconds, deadline=deadline, output=output)
    if task.kind == "portfolio":
        from .portfolio.allocation import score_portfolio
        return score_portfolio(task, session, root, image, stage, deadline=deadline, output=output)
    if task.kind == "end_to_end":
        from .end_to_end import score_submission as score_pipeline
        return score_pipeline(task, session, root, image, stage, component=component, output=output, deadline=deadline)
    raise ValueError(f"no registered code verifier for {task.id}")
