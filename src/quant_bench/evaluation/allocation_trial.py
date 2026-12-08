"""Each validation quarter gets the same fresh account and risk allowance as a hidden quarter."""
from statistics import fmean
import time

import pandas as pd

from .pipeline import score_submission


def score_trial(task, session, bundle, image, deadline):
    start, end = task.validation
    deadline = min(deadline, time.monotonic() + task.grading_seconds)
    quarters = []
    for period in pd.period_range(start, end, freq="Q"):
        bounds = max(start, period.start_time.date()), min(end, period.end_time.date())
        contract = task.model_copy(update={"validation": bounds})
        metrics = score_submission(contract, session, bundle, image, "validation", deadline=deadline)
        quarters.append({"quarter": str(period), **metrics})
    return {"portfolio_utility": fmean(q["portfolio_utility"] for q in quarters),
            "raw_utility": fmean(q["raw_utility"] for q in quarters), "quarters": quarters}

