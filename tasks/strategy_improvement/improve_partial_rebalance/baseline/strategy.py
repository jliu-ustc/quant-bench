"""Medium-term momentum. The engine calls this after each trading close."""
import math
import pandas as pd


def compute_weights(as_of_date, history, portfolio, constraints, signals=None):
    current = pd.Series(portfolio["weights"], dtype=float).sort_index()
    if current.empty:
        return {}
    # Work only with visible, dated closes from the last nine calendar months.
    cutoff = (pd.Timestamp(as_of_date) - pd.Timedelta(days=275)).strftime("%Y-%m-%d")
    recent = history.iloc[history.date.searchsorted(cutoff):]
    close = recent.pivot(index="date", columns="symbol", values="close").reindex(columns=current.index)
    if len(close) <= 120:
        return current.to_dict()
    fast = close.pct_change(20, fill_method=None).rank(axis=1, pct=True)
    slow = close.pct_change(120, fill_method=None).rank(axis=1, pct=True)
    composite = (fast + slow) / 2
    score = composite.tail(40).ewm(span=10, adjust=False).mean().iloc[-1].where(composite.iloc[-1].notna())
    ranked = score.dropna().sort_values(ascending=False, kind="stable").index
    count = max(1, math.ceil(0.10 * len(ranked)))
    buffer = ranked[:math.ceil(0.20 * len(ranked))]
    kept = [s for s in buffer if current[s] > 1e-8][:count]
    held = set(kept)
    selected = kept + [s for s in ranked if s not in held][:count-len(kept)]
    target = pd.Series(0., index=current.index)
    if len(selected):
        vol = close[selected].tail(21).pct_change(fill_method=None).std().clip(lower=0.002)
        inverse = (1 / vol).dropna()
        target.loc[inverse.index] = inverse / inverse.sum()
    free = max(0., 1 - sum(portfolio.get("exit_weights", {}).values()))
    target = (target * free).clip(upper=constraints["max_weight"])
    delta = target - current
    step = min(1., constraints["max_turnover"] / max(delta.abs().sum(), 1e-12))
    return (current + 0.35 * step * delta).to_dict()
