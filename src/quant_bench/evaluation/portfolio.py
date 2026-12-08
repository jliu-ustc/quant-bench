"""Daily target-weight backtest on backward-adjusted open and close returns."""
import math

import numpy as np
import pandas as pd

from quant_bench.contracts import CandidateError, MissingCapability
from .execution import Worker
from .metrics import performance


PRICE_LIMIT_ATOL = 1e-9  # Absolute tolerance in CNY per share.


def _targets(worker, state, symbols, current, rules):
    requested = worker.call("weights", state)
    if not isinstance(requested, dict) or requested.keys() - state["weights"].keys():
        raise CandidateError("invalid weight map")
    if any(type(w) not in (int, float) or not math.isfinite(w) or not 0 <= w <= rules.max_weight
           for w in requested.values()) or sum(requested.values()) > 1 + 1e-9:
        raise CandidateError("budget or position cap exceeded")
    target = np.array([requested.get(s, 0.0) for s in symbols])
    if np.abs(target - current).sum() > rules.max_turnover + 1e-9:
        raise CandidateError("turnover cap exceeded")
    return target


def _quote(panel, column, index, symbols, default=np.nan):
    if column not in panel:
        return np.full((len(index), len(symbols)), default)
    return panel[column].unstack("symbol").reindex(index=index, columns=symbols).to_numpy(dtype=float)


def score(source, panel, period, rules, confirm_halt=None):
    close = panel.close.unstack("symbol").sort_index()
    symbols = close.columns
    dates = close.loc[str(period[0]):str(period[1])].index
    history = close.pct_change(fill_method=None)
    forecasts = -close.pct_change(5, fill_method=None)
    opening = _quote(panel, "open", dates, symbols)
    closing = close.loc[dates].to_numpy(dtype=float)
    raw_open = _quote(panel, "raw_open", dates, symbols)
    halted = (_quote(panel, "suspended", dates, symbols, False) == 1) | (_quote(panel, "volume", dates, symbols) == 0)
    missing = _quote(panel, "source_row_missing", dates, symbols, False) == 1
    upper = _quote(panel, "limit_up", dates, symbols)
    lower = _quote(panel, "limit_down", dates, symbols)
    limited = (rules.price_limits == "directional") & (_quote(panel, "no_price_limit", dates, symbols, False) != 1)

    cash = rules.initial_cash
    holdings = np.zeros(len(symbols))  # Market values at the last close.
    nav, turnover = [cash], []
    last_close = closing[0].copy()
    with Worker(source) as worker:
        for i in range(1, len(dates)):
            day, following = dates[i - 1], dates[i]
            current = holdings / nav[-1]
            state = {"date": str(day.date()), "cash": cash, "weights": dict(zip(symbols, current)),
                     "limits": rules.model_dump(), "predictions": forecasts.loc[day].dropna().to_dict(),
                     "history": {s: history.loc[:day, s].dropna().tail(20).tolist() for s in symbols}}
            target = _targets(worker, state, symbols, current, rules)

            # Overnight returns belong to yesterday's holdings. Unquoted positions keep their last mark.
            valid_open = np.isfinite(opening[i]) & (opening[i] > 0) & ~halted[i]
            mark = np.where(valid_open, opening[i], last_close)
            held = holdings > 0
            holdings[held] *= mark[held] / last_close[held]
            opening_nav = cash + holdings.sum()
            delta = target * opening_nav - holdings
            wants_trade = np.abs(delta) > opening_nav * 1e-12
            upper_applies = limited[i] & np.isfinite(upper[i]) & (upper[i] > 0)
            lower_applies = limited[i] & np.isfinite(lower[i]) & (lower[i] > 0)
            needs_raw = ((delta > 0) & upper_applies) | ((delta < 0) & lower_applies)
            tradable = valid_open & (~needs_raw | (np.isfinite(raw_open[i]) & (raw_open[i] > 0)))
            for j in np.flatnonzero(wants_trade & ~tradable & ~halted[i]):
                if not (confirm_halt and confirm_halt(symbols[j], following, bool(missing[i, j]))):
                    raise MissingCapability(f"{symbols[j]} {following.date()}: missing valid execution open")

            at_upper = upper_applies & (raw_open[i] >= upper[i] - PRICE_LIMIT_ATOL)
            at_lower = lower_applies & (raw_open[i] <= lower[i] + PRICE_LIMIT_ATOL)
            sells = np.where(tradable & wants_trade & ~at_lower, np.maximum(-delta, 0), 0)
            buys = np.where(tradable & wants_trade & ~at_upper, np.maximum(delta, 0), 0)
            cash += sells.sum() * (1 - rules.sell_fee)
            cost = buys.sum() * (1 + rules.buy_fee)
            if cost > cash:
                buys *= cash / cost
            cash = max(0.0, cash - buys.sum() * (1 + rules.buy_fee))
            holdings = np.maximum(0.0, holdings + buys - sells)

            end_mark = np.where(np.isfinite(closing[i]) & (closing[i] > 0) & ~halted[i], closing[i], mark)
            held = holdings > 0
            holdings[held] *= end_mark[held] / mark[held]
            last_close = end_mark
            nav.append(cash + holdings.sum())
            turnover.append((buys.sum() + sells.sum()) / opening_nav)
    return performance(nav, turnover)
