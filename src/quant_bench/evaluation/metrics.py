import math
import numpy as np
import pandas as pd
from quant_bench.contracts import CandidateError, FACTOR_IR_STD_ATOL, FACTOR_VALID_DAY_PERCENT


def member_values(panel, values):
    if "in_universe" not in panel:
        return values
    return values.where(panel.in_universe.unstack("symbol").reindex_like(values))


def open_to_open_returns(panel, bounds=None, *, horizon=1):
    """Decision at close T, entry at open T+1, exit at open T+1+horizon within one partition."""
    opens = panel.open.unstack("symbol").sort_index()
    if bounds is not None:
        opens = opens.loc[str(bounds[0]):str(bounds[1])]
    opens = opens.where(np.isfinite(opens) & (opens > 0))
    # Eligibility belongs to decision day T. Do not condition it on future index changes.
    available = np.isfinite(member_values(panel, panel.close.unstack("symbol").reindex_like(opens)))
    end = horizon + 1
    return (opens.shift(-end) / opens.shift(-1) - 1).where(available).iloc[:-end]


def next_close_returns(prices):
    """Replay the close-to-close label of archived factor-library batches."""
    return prices.shift(-1) / prices - 1


def tail_return(values, returns, reverse=False):
    # Split boundary ties evenly, independent of column order.
    k = max(1, len(values)//20)
    x = -values if reverse else values
    edge = np.partition(x, k-1)[k-1]
    better = x < edge
    return float((returns[better].sum() + (k-better.sum())*returns[x == edge].mean()) / k)


def rank_metrics(pred, target, *, allow_undefined=False):
    pred, target = pred.align(target)
    scores, pearson, tops, bottoms = [], [], [], []
    pairs = 0
    for day in target.index:
        rows = pd.concat([pred.loc[day], target.loc[day]], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        pairs += len(rows)
        if len(rows) >= 3 and rows.nunique().min() > 1:
            values, realized = rows.to_numpy(dtype=float).T
            pearson.append(float(np.corrcoef(values, realized)[0, 1]))
            tops.append(tail_return(values, realized, reverse=True))
            bottoms.append(tail_return(values, realized))
            scores.append(rows.iloc[:, 0].rank().corr(rows.iloc[:, 1].rank()))
    if not scores and allow_undefined and pairs:
        return {"ic": None, "icir": None, "top_5pct_return": None, "bottom_5pct_return": None,
                "rank_ic": None, "rank_icir": None, "valid_days": 0, "pairs": pairs,
                "eligible_pairs": int(target.notna().sum().sum())}
    if not scores:
        raise CandidateError("no valid cross-sectional ranks")
    mean = float(np.mean(scores))
    sd = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0
    ic = float(np.mean(pearson))
    ic_sd = float(np.std(pearson, ddof=1)) if len(pearson) > 1 else 0.0
    return {"ic": ic, "icir": ic/ic_sd if ic_sd > 1e-10 else None,
            "top_5pct_return": float(np.mean(tops)), "bottom_5pct_return": float(np.mean(bottoms)),
            "rank_ic": mean, "rank_icir": mean/sd if sd > 1e-10 else None, "valid_days": len(scores),
            "pairs": pairs, "eligible_pairs": int(target.notna().sum().sum())}


def performance(nav, turnovers):
    values = np.array(nav, dtype=float)
    rets = values[1:] / values[:-1] - 1
    arr = (values[-1] / values[0]) ** (252 / len(rets)) - 1
    dd = float(np.max(1 - values / np.maximum.accumulate(values)))
    sd = rets.std(ddof=1) if len(rets) > 1 else 0
    return {"arr": float(arr), "sr": float(math.sqrt(252)*rets.mean()/sd) if sd > 0 else None,
            "mdd": dd, "cr": float(arr/dd) if dd else None, "mean_turnover": float(np.mean(turnovers)),
            "sessions": len(rets)}


# AlphaBench 31bb94b, ffo/data/worker/factors_performance_test.py (MIT).
def _ir(mean_val: float, std_val: float, std_atol: float) -> float:
    if std_val is None or not np.isfinite(std_val) or std_val <= std_atol:
        return float(0)
    return float(mean_val / std_val)


def summarize_ic_rankic(
    ic_daily: pd.Series, rankic_daily: pd.Series, *, legacy_ir: bool = False
) -> dict[str, float | int | None]:
    ic_mean = float(ic_daily.mean()) if len(ic_daily) else float(0)
    ic_std = float(ic_daily.std(ddof=1)) if len(ic_daily) > 1 else float(0)
    rankic_mean = float(rankic_daily.mean()) if len(rankic_daily) else float(0)
    rankic_std = float(rankic_daily.std(ddof=1)) if len(rankic_daily) > 1 else float(0)
    std_atol = 0.0 if legacy_ir else FACTOR_IR_STD_ATOL
    summary = {
        "ic": ic_mean,
        "icir": _ir(ic_mean, ic_std, std_atol),
        "rank_ic": rankic_mean,
        "rank_icir": _ir(rankic_mean, rankic_std, std_atol),
        "n_dates": int(len(ic_daily.index.unique())),
    }
    if not legacy_ir:
        summary["ic_daily_std"] = ic_std if len(ic_daily) > 1 else None
        summary["rank_ic_daily_std"] = rankic_std if len(rankic_daily) > 1 else None
    return summary


def _daily_turnover(scores: pd.DataFrame) -> pd.Series:
    """Return 1 - Spearman rho for comparable adjacent rows of a session-indexed panel.

    Rows (including empty sessions) define adjacency after sorting by date.
    Scores must already have nonfinite values masked. Each pair needs at least
    five common scores and nonconstant ranks on both sides.
    """
    turnovers = {}
    prev = None
    for date, curr in scores.sort_index().iterrows():
        if prev is not None:
            common = curr.notna() & prev.notna()
            if common.sum() >= 5:
                c = curr[common].rank()
                p = prev[common].rank()
                if c.nunique() > 1 and p.nunique() > 1:
                    if c.equals(p):
                        turnovers[date] = 0.0
                    elif c.equals(len(p) + 1 - p):
                        turnovers[date] = 2.0
                    else:
                        rho = c.corr(p)
                        if np.isfinite(rho):
                            turnovers[date] = 1.0 - float(np.clip(rho, -1.0, 1.0))
        prev = curr

    return pd.Series(turnovers, dtype=float)


def factor_metrics(scores, labels, *, legacy_ir=False, complete_days_only=False, require_all_scores=False):
    labels = labels.where(np.isfinite(labels))
    scores = scores.reindex_like(labels).replace([np.inf, -np.inf], np.nan)
    required = labels.notna()
    answered = required & scores.notna()
    eligible_pairs = int(required.sum().sum())
    pairs = int(answered.sum().sum())
    market_days = labels.nunique(axis=1) >= 2
    eligible_days = int(market_days.sum())

    # Both rankings must use the same stocks, including when scores are missing.
    days = (scores.where(answered).nunique(axis=1) >= 2) & (labels.where(answered).nunique(axis=1) >= 2)
    if complete_days_only:  # Replay batches created under the previous coverage rule.
        days &= ~(required & ~answered).any(axis=1)
    ic, rank_ic = {}, {}
    for day in labels.index[days]:
        x = scores.loc[day, answered.loc[day]]
        y = labels.loc[day, answered.loc[day]]
        ic[day] = x.corr(y)
        rank_ic[day] = x.rank().corr(y.rank())
    valid_days = len(rank_ic)

    reasons = []
    if not eligible_days:
        eligibility = "not_evaluable"
        reasons.append("no_eligible_days")
    else:
        if (require_all_scores or complete_days_only) and pairs < eligible_pairs:  # Archived batches only.
            reasons.append("missing_scores")
        if 100 * valid_days < FACTOR_VALID_DAY_PERCENT * eligible_days:
            reasons.append("insufficient_valid_days")
        eligibility = "ineligible" if reasons else "eligible"

    empty = dict.fromkeys(("ic", "icir", "rank_ic", "rank_icir"))
    if not legacy_ir:
        empty.update(ic_daily_std=None, rank_ic_daily_std=None)
    summary = summarize_ic_rankic(pd.Series(ic), pd.Series(rank_ic), legacy_ir=legacy_ir) if valid_days else empty
    result = {key: summary[key] if eligibility == "eligible" else None for key in empty}
    if eligibility == "ineligible" and valid_days:
        result["diagnostics"] = {key: summary[key] for key in ("ic", "rank_ic")}
    turnover = _daily_turnover(scores)
    result.update(eligibility=eligibility, reasons=reasons, pairs=pairs, eligible_pairs=eligible_pairs,
                  n_dates=int(answered.any(axis=1).sum()), valid_days=valid_days, eligible_days=eligible_days,
                  factor_rank_turnover=float(turnover.mean()) if len(turnover) else None,
                  factor_rank_turnover_pairs=len(turnover))
    return result
