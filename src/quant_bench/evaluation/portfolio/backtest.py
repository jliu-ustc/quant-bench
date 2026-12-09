"""Opening-auction proxy using historical raw share volume and fixed one-way slippage."""
from dataclasses import dataclass

import numpy as np


def share_caps(panel, dates, symbols, rules):
    volume = panel.volume.unstack("symbol").sort_index().reindex(columns=symbols)
    if "suspended" in panel:
        halted = panel.suspended.unstack("symbol").reindex_like(volume).eq(True)
        volume = volume.mask(halted, 0.)
    volume = volume.where(np.isfinite(volume) & (volume >= 0))
    prior = volume.rolling(rules.volume_lookback, min_periods=1).mean().shift(1)
    return np.floor(prior.reindex(dates).fillna(0.).to_numpy() * rules.max_volume_fraction)


@dataclass
class OpenFills:
    cash: float
    position_change: np.ndarray
    buy_value: np.ndarray
    sell_value: np.ndarray
    fill_price: np.ndarray
    slippage: np.ndarray
    limited: np.ndarray


def match_open(cash, buys, sells, raw_open, cap_shares, buy_ceiling, sell_floor, rules):
    """Inputs buys/sells are order values at the reference open, after exchange restrictions."""
    price = np.where(np.isfinite(raw_open) & (raw_open > 0), raw_open, 0.)
    capacity = cap_shares * price
    limited = (buys > capacity) | (sells > capacity)
    buy_mark = np.minimum(buys, capacity)
    sell_mark = np.minimum(sells, capacity)
    slip = rules.slippage_bps / 10000
    buy_price = np.minimum(price * (1 + slip), buy_ceiling)
    sell_price = np.maximum(price * (1 - slip), sell_floor)
    buy_ratio = np.divide(buy_price, price, out=np.ones_like(price), where=price > 0)
    sell_ratio = np.divide(sell_price, price, out=np.ones_like(price), where=price > 0)
    sell_value = sell_mark * sell_ratio
    buy_value = buy_mark * buy_ratio
    cash += sell_value.sum() * (1 - rules.sell_fee)
    cost = buy_value.sum() * (1 + rules.buy_fee)
    if cost > cash:
        scale = cash / cost
        buy_mark *= scale
        buy_value *= scale
    cash = max(0., cash - buy_value.sum() * (1 + rules.buy_fee))
    fill_price = np.where(buy_value > 0, buy_price, np.where(sell_value > 0, sell_price, np.nan))
    return OpenFills(cash, buy_mark - sell_mark, buy_value, sell_value, fill_price,
                     (buy_value - buy_mark) + (sell_mark - sell_value), limited)


# === Daily target-weight backtest ===
"""Daily target-weight backtest on backward-adjusted open and close returns."""
import math

import numpy as np
import pandas as pd

from quant_bench.contracts import CandidateError, MissingCapability, VolumeLimitedTrading
from ..metrics import performance


PRICE_LIMIT_ATOL = 1e-9  # Absolute tolerance in CNY per share.


def _targets(requested, state, symbols, current, rules, *, drift=False):
    if not isinstance(requested, dict) or requested.keys() - state["weights"].keys():
        raise CandidateError("invalid weight map")
    tolerance = 1e-8 if drift else 1e-9
    if any(type(w) not in (int, float) or not math.isfinite(w) for w in requested.values()):
        raise CandidateError("invalid weight map")
    target = np.array([requested.get(s, 0.0) for s in symbols], dtype=float)
    cap = np.maximum(current, rules.max_weight) if drift else rules.max_weight
    if np.any(target < (-tolerance if drift else 0)) or np.any(target > cap + (tolerance if drift else 0)) or target.sum() > 1 + tolerance:
        raise CandidateError("budget or position cap exceeded")
    target = np.maximum(0., target)
    if np.abs(target - current).sum() > rules.max_turnover + tolerance:
        raise CandidateError("turnover cap exceeded")
    return target


def _quote(panel, column, index, symbols, default=np.nan):
    if column not in panel:
        return np.full((len(index), len(symbols)), default)
    return panel[column].unstack("symbol").reindex(index=index, columns=symbols).to_numpy(dtype=float)


def score(strategy, panel, period, rules, confirm_halt=None, *, signals=None, output=None,
          rebalance_every=1, monitor=None, holding_list=None, minimum_weight=0.):
    """The optional cadence applies only to discretionary decisions, counted in sessions."""
    if type(rebalance_every) is not int or rebalance_every < 1:
        raise ValueError("rebalance_every requires a positive session count and a daily strategy")
    close = panel.close.unstack("symbol").sort_index()
    symbols = close.columns
    dates = close.loc[str(period[0]):str(period[1])].index
    membership = (panel.in_universe.unstack("symbol").loc[dates, symbols].to_numpy(dtype=bool)
                  if "in_universe" in panel else None)
    opening = _quote(panel, "open", dates, symbols)
    closing = close.loc[dates].to_numpy(dtype=float)
    raw_open = _quote(panel, "raw_open", dates, symbols)
    halted = (_quote(panel, "suspended", dates, symbols, False) == 1) | (_quote(panel, "volume", dates, symbols) == 0)
    missing = _quote(panel, "source_row_missing", dates, symbols, False) == 1
    upper = _quote(panel, "limit_up", dates, symbols)
    lower = _quote(panel, "limit_down", dates, symbols)
    limited = (rules.price_limits == "directional") & (_quote(panel, "no_price_limit", dates, symbols, False) != 1)
    caps = share_caps(panel, dates, symbols, rules) if isinstance(rules, VolumeLimitedTrading) else None
    slippage = 0.
    volume_limited_orders = 0
    execution_ledger = []

    cash = rules.initial_cash
    holdings = np.zeros(len(symbols))  # Market values at the last close.
    nav, turnover = [cash], []
    last_close = closing[0].copy()
    fills = {}
    ledger = []
    open_navs = []
    fees = 0.
    for i in range(1, len(dates)):
        day, following = dates[i - 1], dates[i]
        current = holdings / nav[-1]
        terminal = i == len(dates) - 1
        active = membership[i - 1] if membership is not None else slice(None)
        if holding_list is not None:
            active = active & holding_list.loc[day, symbols].to_numpy(dtype=bool)
        eligible = symbols[active]
        state = {"cash": float(cash), "weights": dict(zip(eligible, current[active].tolist()))}
        if membership is not None:
            # Pending exits are part of NAV but cannot be targeted or recycled as cash.
            state["exit_weights"] = {symbols[j]: float(current[j])
                                     for j in np.flatnonzero(~active & (holdings > 0))}
        scheduled = (i - 1) % rebalance_every == 0
        if not terminal and scheduled:
            state.update(nav=float(nav[-1]), fills=fills)
            signal = None if signals is None else (signals.loc[day].dropna().to_dict() if day in signals.index else {})
            if signal is not None and membership is not None:
                signal = {s: v for s, v in signal.items() if s in state["weights"]}
            constraints = rules.model_dump()
            if monitor is not None:
                constraints = monitor.constraints(day, state, constraints)
            requested = strategy(day, state, constraints, signal)
            target = np.zeros(len(symbols))
            target[active] = _targets(requested, state, eligible, current[active], rules, drift=True)
            if (target[active] < minimum_weight - 1e-8).any():
                raise CandidateError("required holding below minimum target weight")

        # Overnight returns belong to yesterday's holdings. Unquoted positions keep their last mark.
        valid_open = np.isfinite(opening[i]) & (opening[i] > 0) & ~halted[i]
        mark = np.where(valid_open, opening[i], last_close)
        held = holdings > 0
        holdings[held] *= mark[held] / last_close[held]
        opening_nav = cash + holdings.sum()
        if terminal:
            # Mark at the last open. Do not open a position without its exit window.
            nav.append(opening_nav)
            if monitor is not None:
                monitor.observe(day, following, holdings, cash)
            break
        open_navs.append(opening_nav)
        # Only the exchange simulator sees the next session's changes. Cancel buys
        # and attempt forced liquidation on exit, subject to normal execution friction.
        exit_order = ~membership[i] if membership is not None else np.zeros(len(symbols), dtype=bool)
        if scheduled:
            delta = np.where(exit_order, 0., target * opening_nav) - holdings
        else:
            # Hold shares through price gaps. Reapplying close weights here would
            # create real trades. Removed names still go through the normal exit path.
            delta = np.where(exit_order, -holdings, 0.)
            target = np.where(exit_order, 0., holdings / opening_nav)
        wants_trade = np.abs(delta) > opening_nav * 1e-12
        upper_applies = limited[i] & np.isfinite(upper[i]) & (upper[i] > 0)
        lower_applies = limited[i] & np.isfinite(lower[i]) & (lower[i] > 0)
        needs_raw = ((delta > 0) & upper_applies) | ((delta < 0) & lower_applies)
        if caps is not None:
            needs_raw = wants_trade
        tradable = valid_open & (~needs_raw | (np.isfinite(raw_open[i]) & (raw_open[i] > 0)))
        for j in np.flatnonzero(wants_trade & ~tradable & ~halted[i] & ~exit_order):
            if not (confirm_halt and confirm_halt(symbols[j], following, bool(missing[i, j]))):
                raise MissingCapability(f"{symbols[j]} {following.date()}: missing valid execution open")

        at_upper = upper_applies & (raw_open[i] >= upper[i] - PRICE_LIMIT_ATOL)
        at_lower = lower_applies & (raw_open[i] <= lower[i] + PRICE_LIMIT_ATOL)
        sells = np.where(tradable & wants_trade & ~at_lower, np.maximum(-delta, 0), 0)
        buys = np.where(tradable & wants_trade & ~at_upper, np.maximum(delta, 0), 0)
        if caps is None:
            cash += sells.sum() * (1 - rules.sell_fee)
            cost = buys.sum() * (1 + rules.buy_fee)
            if cost > cash:
                buys *= cash / cost
            cash = max(0.0, cash - buys.sum() * (1 + rules.buy_fee))
            holdings = np.maximum(0.0, holdings + buys - sells)
        else:
            executed = match_open(cash, buys, sells, raw_open[i], caps[i],
                                  np.where(upper_applies, upper[i], np.inf),
                                  np.where(lower_applies, lower[i], 0.), rules)
            cash, buys, sells = executed.cash, executed.buy_value, executed.sell_value
            holdings = np.maximum(0., holdings + executed.position_change)
            slippage += executed.slippage.sum()
            volume_limited_orders += int(executed.limited.sum())
            if output is not None:
                for j in np.flatnonzero(wants_trade):
                    execution_ledger.append((following, symbols[j], raw_open[i,j], caps[i,j],
                                             executed.fill_price[j], executed.slippage[j], executed.limited[j]))
        if monitor is not None:
            monitor.observe(day, following, holdings, cash)

        reported = active if membership is None else active | (buys > 0) | (sells > 0)
        fills = dict(zip(symbols[reported], (buys - sells)[reported].tolist()))
        fees += buys.sum() * rules.buy_fee + sells.sum() * rules.sell_fee
        if output is not None:
            ledger.extend((day, following, s, current[j], target[j], buys[j], sells[j], opening_nav)
                          for j, s in enumerate(symbols)
                          if membership is None or reported[j] or current[j] > 0)
        end_mark = np.where(np.isfinite(closing[i]) & (closing[i] > 0) & ~halted[i], closing[i], mark)
        held = holdings > 0
        holdings[held] *= end_mark[held] / mark[held]
        last_close = end_mark
        nav.append(cash + holdings.sum())
        turnover.append((buys.sum() + sells.sum()) / opening_nav)
    # Rebase daily P&L on execution opens; fees at an open belong to the new position.
    result = performance([rules.initial_cash, *open_navs[1:], nav[-1]], turnover)
    result["fees"] = float(fees)
    if caps is not None:
        result.update(slippage_cost=float(slippage), volume_limited_orders=volume_limited_orders)
    if monitor is not None:
        result.update(monitor.result([rules.initial_cash, *open_navs[1:], nav[-1]], output))
    if membership is not None:
        result["unliquidated_exits"] = {symbols[j]: float(holdings[j])
                                        for j in np.flatnonzero(~membership[-1] & (holdings > 0))}
    if output is not None:
        trades = pd.DataFrame(ledger, columns=["date", "execution_date", "symbol", "previous_weight",
                              "target_weight", "buy", "sell", "open_nav"])
        if caps is not None:
            details = pd.DataFrame(execution_ledger, columns=["execution_date", "symbol", "raw_open",
                                   "volume_cap_shares", "raw_fill_price", "slippage_cost", "volume_limited"])
            trades = trades.merge(details, how="left", on=["execution_date", "symbol"], validate="one_to_one")
        trades.to_parquet(output / "trades.parquet", index=False)
        pd.DataFrame({"date": dates[1:], "nav": [*open_navs, nav[-1]]}).to_parquet(output / "nav.parquet", index=False)
    return result

