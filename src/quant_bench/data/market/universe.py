"""Align historical index intervals with published changes and delistings."""
from datetime import date

import pandas as pd


def published_index_changes():
    """Verified published changes, including issues no longer in the current index."""
    from importlib.resources import files
    import json

    source = files("quant_bench.data.market").joinpath("index_changes.json")
    rows = json.loads(source.read_text(encoding="utf-8"))
    return [(r["universe"], date.fromisoformat(r["effective"]), r["add"], r["drop"]) for r in rows]


def truncate_delisted_members(membership, trade_dates, delist_dates):
    """Membership ends on the last trading session before a known delisting."""
    from bisect import bisect_left

    out = membership.copy()
    if out.empty:
        return out
    days = sorted(trade_dates)
    keep = []
    for row in out.itertuples():
        delisted = delist_dates.get(row.symbol)
        if pd.notna(delisted) and delisted <= row.end_date:
            pos = bisect_left(days, delisted)
            if not pos or days[pos - 1] < row.start_date:
                continue
            out.at[row.Index, "end_date"] = days[pos - 1]
        keep.append(row.Index)
    return out.loc[keep].reset_index(drop=True)


def align_constituent_changes(membership, trade_dates, entries, notices=()):
    """Apply dated changes to the matching membership episode, moving exits with entries."""
    days = sorted(trade_dates)
    if not days or membership.empty:
        return membership.copy(), []
    previous = dict(zip(days[1:], days[:-1]))
    out = membership.copy()
    applied = []
    for universe, group in membership.groupby("universe", observed=True):
        active = group[group.end_date == days[-1]]
        # Each current admission describes only the current membership episode.
        known = {r.Index: entries[(universe, r.symbol)] for r in active.itertuples()
                 if (universe, r.symbol) in entries}
        for observed, incoming in group.groupby("start_date"):
            if observed not in previous:
                continue
            outgoing = group[group.end_date == previous[observed]]
            dates = {known[i] for i in incoming.index if i in known}
            # When coverage is incomplete, require the published roster for both sides.
            changes = []
            for uni, day, add, drop in notices:
                if uni != universe or set(add) != set(incoming.symbol):
                    continue
                # A merger successor can list after its predecessor has already left.
                former = group[group.symbol.isin(drop)]
                already_left = (outgoing.empty and not former.empty and
                                (former.end_date < day).all())
                if set(drop) == set(outgoing.symbol) or already_left:
                    changes.append(day)
            if len(changes) == 1:
                actual = changes[0]
                if dates and dates != {actual}:
                    continue
            elif len(incoming) == len(outgoing) and len(dates) == 1 and all(i in known for i in incoming.index):
                actual = next(iter(dates))
            else:
                continue
            if actual == observed or actual not in previous:
                continue
            lo, hi = sorted([actual, observed])
            # Do not move a roster across another membership change.
            if group.start_date.between(lo, hi, inclusive="neither").any():
                continue
            if (incoming.end_date < actual).any() or (outgoing.start_date >= actual).any():
                continue
            out.loc[incoming.index, "start_date"] = actual
            out.loc[outgoing.index, "end_date"] = previous[actual]
            applied.append({"universe": universe, "observed": observed.isoformat(),
                            "effective": actual.isoformat(), "additions": sorted(incoming.symbol),
                            "removals": sorted(outgoing.symbol)})
    return out, applied
