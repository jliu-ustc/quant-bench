"""Cross-sectional comparisons on one stage of a factor-library task."""
import numpy as np

from ..contracts import (
    DEFAULT_FACTOR_MIN_VALID_DAYS, LEGACY_COMPLETE_DAY_VERSIONS, LEGACY_FULL_COVERAGE_VERSIONS, LEGACY_LIBRARY_FACTOR_VERSIONS, LEGACY_LIBRARY_IR_VERSIONS,
)
from .factor import formula
from .metrics import factor_metrics, member_values, next_close_returns, open_to_open_returns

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


def compare(left, right, available, target, *, min_valid_days=DEFAULT_FACTOR_MIN_VALID_DAYS, measure_gain=True):
    stocks = available.sum(axis=1)
    possible = int((stocks >= 5).sum())
    common = available & np.isfinite(left) & np.isfinite(right)
    count = common.sum(axis=1)
    enough = (count >= 5) & (count * 5 >= stocks * 4)
    rho = rank_corr(left.where(common), right.where(common)).where(enough).dropna()
    days = len(rho)
    sufficient = days >= min_valid_days and 10 * days >= 9 * possible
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
    matched = n_days >= min_valid_days and n_days * 10 >= 9 * possible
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
    def __init__(self, task, session, stage, *, evaluator=None):
        self.min_valid_days = task.factor_library_rules.min_valid_days
        self.panel = session.history(stage)
        start, end = getattr(task, stage)
        prices = member_values(self.panel, self.panel.close.unstack("symbol").loc[str(start):str(end)])
        if evaluator in LEGACY_LIBRARY_FACTOR_VERSIONS:
            self.target = next_close_returns(prices).iloc[:-1]
        else:
            self.target = open_to_open_returns(self.panel, (start, end), horizon=task.horizon)
        self.available = np.isfinite(prices.reindex_like(self.target))
        self.references = {}
        library = task.reference_library
        if library and (library.standard or library.qlib_columns):
            # Built-in Qlib formulas can use operators outside the submission language.
            frame = library.compute(self.panel)
            for member in library.members:
                self.references[member["id"]] = frame[member["name"]].unstack("symbol").reindex_like(self.target)

    def values(self, source):
        scores = formula(source, self.panel).reindex_like(self.target)
        return scores.where(self.available) if "in_universe" in self.panel else scores

    def comparisons(self, values, members, *, measure_gain=False):
        rows = []
        for member in members:
            key = member["id"]
            if key not in self.references:
                self.references[key] = self.values(member["source"])
            row = compare(values, self.references[key], self.available, self.target,
                          min_valid_days=self.min_valid_days, measure_gain=measure_gain)
            rows.append(dict(id=key, name=member["name"], **row))
        return rows

    def score(self, values, members, *, evaluator=None):
        metrics = factor_metrics(values, self.target, legacy_ir=evaluator in LEGACY_LIBRARY_IR_VERSIONS,
                                 complete_days_only=evaluator in LEGACY_COMPLETE_DAY_VERSIONS,
                                 require_all_scores=evaluator in LEGACY_FULL_COVERAGE_VERSIONS)
        metrics["library_similarity"] = nearest(self.comparisons(values, members))
        return metrics
