"""Normalize implemented distributions and reconcile research and execution prices."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

import numpy as np
import pandas as pd

from ..contracts import DataConflict, MissingCapability

CENT = Decimal("0.01")


# Audited differential-dividend ex-reference overrides (used when BaoStock preclose is absent).
EX_REFERENCE_OVERRIDES: dict[tuple[str, date], Decimal] = {
    ("sh689009", date(2025, 6, 13)): Decimal("59.43"),
    ("sh689009", date(2026, 8, 7)): Decimal("41.38"),
}


def cents(value):
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Distribution:
    record: pd.Timestamp
    cash: Decimal
    shares: Decimal
    holder_shares: Decimal | None = None

    pay_date: pd.Timestamp | None = None
    listing_date: pd.Timestamp | None = None

    @property
    def effective_shares(self) -> Decimal:
        return self.shares if self.holder_shares is None else self.holder_shares


def optional_day(value):
    day = pd.to_datetime(value)
    return None if pd.isna(day) else day.normalize()


def distributions(symbol, rows, start=None, end=None):
    events = defaultdict(list)
    seen = {}
    for row in rows:
        if not row.get("实施方案公告日期") or not row.get("除权日"):
            continue
        ex = pd.Timestamp(row["除权日"]).normalize()
        if (start is not None and ex < start) or (end is not None and ex > end):
            continue
        try:
            reg = pd.Timestamp(row.get("股权登记日"))
            rates = [Decimal(str(row.get(k) or 0)) / 10 for k in ("派息比例", "送股比例", "转增比例")]
        except (ValueError, TypeError, InvalidOperation) as exc:
            raise MissingCapability(f"{symbol} {ex.date()}: incomplete implemented distribution") from exc
        if any(not n.is_finite() or n < 0 for n in rates) or not any(rates) or pd.isna(reg) or reg >= ex:
            raise MissingCapability(f"{symbol} {ex.date()}: incomplete implemented distribution")
        event = Distribution(reg.normalize(), rates[0], rates[1] + rates[2],
                             pay_date=optional_day(row.get("派息日")),
                             listing_date=optional_day(row.get("红股上市日")))
        key = (ex, row.get("报告时间"), row.get("分红类型"))
        if key in seen:
            if seen[key] != event:
                raise DataConflict(f"{symbol} {ex.date()}: conflicting dividend records")
            continue
        seen[key] = event
        events[ex].append(event)
    return events


def adjusted_prices(symbol, raw, adjusted, factors, portfolio):
    if not raw.index.equals(adjusted.index):
        raise DataConflict(f"{symbol}: raw and hfq trading dates differ")
    if factors is None:
        # Tencent quotes all four adjusted prices directly and supplies no multiplier.
        quotes = adjusted.loc[raw.close.notna(), ["open", "high", "low", "close"]]
        if (raw.empty and not portfolio) or not np.isfinite(quotes).all().all() or (quotes <= 0).any().any():
            raise DataConflict(f"{symbol}: incomplete or invalid upstream hfq quotes")
        factor = np.nan
    else:
        factor = factors.reindex(raw.index, method="ffill")
        if (raw.empty and not portfolio) or factor.isna().any() or not np.isfinite(factor).all() or (factor <= 0).any():
            raise MissingCapability(f"{symbol}: missing historical hfq factor or price")
        actual = raw.close * factor
        bad = (raw.close.isna() != adjusted.close.isna()) | ((actual - adjusted.close).abs() > 0.00500001)
        if bad.any():
            day = bad[bad].index[0]
            raise DataConflict(f"{symbol} {day.date()}: raw close {raw.close[day]} x {factor[day]} differs from hfq {adjusted.close[day]}")
    adjusted = adjusted.assign(hfq_factor=factor, volume=raw.volume)
    if "amount" in raw:
        adjusted["amount"] = raw.amount
    elif "amount" in adjusted:
        adjusted = adjusted.drop(columns="amount")
    return adjusted


def reconcile(symbol, dates, raw, adjusted, factors, events, portfolio):
    adjusted = adjusted_prices(symbol, raw, adjusted, factors, portfolio)
    previous_day = raw.close.loc[:dates[0]].dropna().index
    previous_day = previous_day[previous_day < dates[0]]
    if previous_day.empty and not portfolio:
        raise MissingCapability(f"{symbol} {dates[0].date()}: missing preceding quote")
    # A stock can have no quote at all during a suspension. Preserve the unknown
    # opening reference until an actual quote or a confirmed order needs it.
    last = dates[0] - pd.Timedelta(days=1) if previous_day.empty else previous_day[-1]
    reference = None if previous_day.empty else Decimal(str(raw.at[last, "close"]))
    expected = {day for day in events if last < day <= dates[-1]}
    if not expected.issubset(dates):
        day = min(expected.difference(dates))
        raise DataConflict(f"{symbol} {day.date()}: ex-date outside trading calendar")
    if factors is not None:
        previous_factors = factors.shift()
        changed = (previous_factors.notna() & factors.ne(previous_factors)
                   & (factors.index > last) & (factors.index <= dates[-1]))
        changes = set(factors.index[changed])
        if changes != expected:
            day = min(changes ^ expected)
            raise DataConflict(f"{symbol} {day.date()}: hfq change and ex-date disagree")
    ref_prices, daily_events = [], []
    for day in dates:
        today = events.get(day, ())
        if today and reference is not None:
            unadjusted_reference = reference
            cash = sum((event.cash for event in today), Decimal(0))
            shares = sum((event.shares for event in today), Decimal(0))
            reference = EX_REFERENCE_OVERRIDES.get((symbol, day.date()))
            if reference is None:
                reference = cents((unadjusted_reference - cash) / (1 + shares))
            if reference <= 0:
                raise DataConflict(f"{symbol} {day.date()}: non-positive distribution reference")
            if factors is not None:
                before, after = previous_factors[day], factors[day]
                implied = float(unadjusted_reference) * before / after
                # Vendor factors and the published reference use different rounding precision.
                if abs(float(reference) - implied) > 0.01000001:
                    raise DataConflict(f"{symbol} {day.date()}: distribution reference {reference} disagrees with hfq {before} -> {after}")
        daily_events.append(tuple(today))
        ref_prices.append(float(reference) if reference is not None else np.nan)
        if day in raw.index and pd.notna(raw.at[day, "close"]):
            reference = Decimal(str(raw.at[day, "close"]))
    execution = raw.reindex(dates)
    if portfolio:
        execution = execution.assign(reference=ref_prices, distributions=daily_events,
                                     source_row_missing=~dates.isin(raw.index))
    return adjusted.reindex(dates), execution
