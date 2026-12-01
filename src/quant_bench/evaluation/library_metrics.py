"""Cross-sectional comparisons on one stage of a factor-library task."""
import numpy as np

from .factor import formula
from .metrics import factor_metrics, next_close_returns

MIN_DAYS = 60
MIN_RANK_IC = 0.02
HIGH_SIMILARITY = 0.80
MIN_GAIN = 0.005
RELATIVE_GAIN = 0.10


def rank_corr(left, right):
    """Row-wise Spearman on pre-aligned, jointly masked stock panels."""
    x = left.rank(axis=1)
    y = right.rank(axis=1)
    x = x.sub(x.mean(axis=1), axis=0)
    y = y.sub(y.mean(axis=1), axis=0)
    scale = np.sqrt(x.pow(2).sum(axis=1) * y.pow(2).sum(axis=1))
    return (x * y).sum(axis=1).div(scale.where(scale > 0)).clip(-1, 1)


def compare(left, right, available, target, *, measure_gain=True):
    stocks = available.sum(axis=1)
    possible = int((stocks >= 5).sum())
    common = available & np.isfinite(left) & np.isfinite(right)
    count = common.sum(axis=1)
    enough = (count >= 5) & (count * 5 >= stocks * 4)
    rho = rank_corr(left.where(common), right.where(common)).where(enough).dropna()
    days = len(rho)
    sufficient = days >= MIN_DAYS and 10 * days >= 9 * possible
    result = {"status": "ok" if sufficient else "insufficient_overlap",
              "correlation": float(rho.mean()) if sufficient else None,
              "valid_days": days, "possible_days": possible}

    if not measure_gain or not sufficient or abs(result["correlation"]) < HIGH_SIMILARITY:
        return result

    # Both upgrade scores must use the exact same stocks, dates and outcomes.
    paired = common & np.isfinite(target)
    n = paired.sum(axis=1)
    paired_days = enough & (n >= 5) & (n * 5 >= 4 * stocks) & enough.index.isin(rho.index)
    truth = target.where(paired)
    x = rank_corr(left.where(paired), truth)
    y = rank_corr(right.where(paired), truth)
    valid = paired_days & x.notna() & y.notna()
    n_days = int(valid.sum())
    matched = n_days >= MIN_DAYS and n_days * 10 >= 9 * possible
    result.update(paired_days=n_days, candidate_rank_ic=float(x[valid].mean()) if matched else None,
                  reference_rank_ic=float(y[valid].mean()) if matched else None)
    return result


def nearest(comparisons):
    usable = [row for row in comparisons if row["correlation"] is not None]
    best = min(usable, key=lambda row: (-abs(row["correlation"]), row["id"])) if usable else None
    return {"status": "ok" if usable and len(usable) == len(comparisons) else "indeterminate",
            "nearest": {k: best[k] for k in ("id", "name", "correlation", "valid_days")} if best else None,
            "compared": len(usable), "total": len(comparisons)}


class FactorStage:
    def __init__(self, task, session, stage):
        self.panel = session.history(stage)
        start, end = getattr(task, stage)
        prices = self.panel.close.unstack("symbol").loc[str(start):str(end)]
        self.target = next_close_returns(prices).iloc[:-1]
        self.available = np.isfinite(prices.iloc[:-1])
        self.references = {}

    def values(self, source):
        return formula(source, self.panel).reindex_like(self.target)

    def comparisons(self, values, members, *, measure_gain=False):
        rows = []
        for member in members:
            key = member["id"]
            if key not in self.references:
                self.references[key] = self.values(member["source"])
            row = compare(values, self.references[key], self.available, self.target, measure_gain=measure_gain)
            rows.append(dict(id=key, name=member["name"], **row))
        return rows

    def score(self, values, members, *, legacy_ir=False):
        metrics = factor_metrics(values, self.target, legacy_ir=legacy_ir)
        metrics["library_similarity"] = nearest(self.comparisons(values, members))
        return metrics
