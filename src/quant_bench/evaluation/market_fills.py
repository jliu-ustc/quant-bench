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
