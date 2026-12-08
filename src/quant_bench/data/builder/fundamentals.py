"""Offline acquisition and close-of-day alignment of A-share fundamentals."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa

from . import financial_sources as sources
from .filing_reports import load_disclosures
from quant_bench.data.snapshot.schema import FUNDAMENTALS_PIT_SCHEMA, atomic_write_parquet


def _bao_rows(cache, key, loader, *, pinned):
    try:
        return cache.get_or_fetch(key, loader)
    except (RuntimeError, ConnectionError, TimeoutError):
        if pinned:
            raise
        return []


def fetch_share_inputs(symbol, start, end, cache):
    daily = cache.get_or_fetch(f"em_daily_{symbol}_{start}_{end}", lambda: sources.daily_equity(symbol, start, end))
    capital = cache.get_or_fetch(f"em_equity_events_{symbol}_{end}", lambda: sources.equity_events(symbol))
    return daily, capital


def fetch_inputs(symbol, start, end, client, provider, cache, *, stock_sources=None, used_sources=None, share_inputs=None):
    """Read a pinned selection on replay, or fall back to dated quotes and statements."""
    pinned = stock_sources is not None
    choice = stock_sources or {"valuation": "baostock", "reports": "baostock"}
    daily, capital = share_inputs if share_inputs is not None else fetch_share_inputs(symbol, start, end, cache)
    bao = []
    if choice["valuation"] == "baostock":
        bao = _bao_rows(cache, f"valuation_{symbol}_{start}_{end}",
                        lambda: client.fetch_valuations(symbol, start, end), pinned=pinned)
        quotes = {r["date"]: dict(r) for r in daily}
        for row in bao:
            quote = quotes.setdefault(row["date"], {})
            quote.update({k: v for k, v in row.items() if v is not None and v != ""})
        daily = list(quotes.values())
    reports = []
    if choice["reports"] == "baostock":
        reports = _bao_rows(cache, f"quarterly_profit_{symbol}_{start.year - 1}_{end}",
                            lambda: client.fetch_profits(symbol, start, end), pinned=pinned)
    use_statements = choice["reports"] == "statements" or (not reports and not pinned)
    if use_statements:
        notices = cache.get_or_fetch(f"em_disclosure_{symbol}_{end}", lambda: sources.disclosure_dates(symbol))
        income = cache.get_or_fetch(f"sina_lrb_{symbol}_{end}", lambda: sources.statement_values(symbol, "lrb"))
        balance = cache.get_or_fetch(f"sina_fzb_{symbol}_{end}", lambda: sources.statement_values(symbol, "fzb"))
        reports = sources.average_roe(notices, income, balance)
    if used_sources is not None:
        used_sources.update(valuation="baostock" if bao else "eastmoney",
                            reports="statements" if use_statements else "baostock")
    return daily, reports, capital


def _day(value):
    return date.fromisoformat(str(value)[:10]) if value and str(value) not in ("NaT", "nan") else None


def _report_history(rows):
    disclosed = []
    for row in rows:
        pub, period = _day(row["published"]), _day(row["period"])
        if pub and period and period <= pub:
            disclosed.append((max(pub, _day(row.get("known")) or pub), period, pub, row["roe"]))
    dates, reports = [], []
    for known, period, pub, roe in sorted(disclosed, key=lambda r: (r[0], r[1], r[2])):
        if not reports or period >= reports[-1][0]:
            dates.append(known + timedelta(days=1))  # Date-only disclosure may be after the close.
            reports.append((period, pub, roe))
    return dates, reports


def _capital_history(rows, field="shares"):
    by_date = defaultdict(list)
    for row in rows:
        effective, pub = _day(row["effective"]), _day(row["published"])
        if effective and row.get(field) is not None and row[field] >= 0:
            by_date[effective].append((pub, row[field]))
    starts, versions = [], []
    last_amount = last_known = None
    for effective, records in sorted(by_date.items()):
        amounts = {n for _, n in records}
        amount = next(iter(amounts)) if len(amounts) == 1 else None
        known = defaultdict(set)
        if amount is not None and amount == last_amount and last_known is not None:
            known[last_known].add(amount)  # A quarterly confirmation repeats already public capital.
        for pub, n in records:
            if pub:
                known[pub + timedelta(days=1)].add(n)
        dates = sorted(known)
        values = [next(iter(known[d])) if len(known[d]) == 1 else None for d in dates]
        starts.append(effective)
        versions.append((dates, values))
        last_amount = amount
        last_known = dates[0] if dates and amount is not None else None
    return starts, versions


def _capital_on(day, history):
    starts, changes = history
    i = bisect_right(starts, day) - 1
    if i >= 0:
        known, amounts = changes[i]
        j = bisect_right(known, day) - 1
        if j >= 0:
            return amounts[j]
    return None


def upstream_float_on(day, quote, history):
    amount = quote.get("float_shares")
    if amount is not None and amount > 0:
        return amount, "eastmoney_daily"
    amount = _capital_on(day, history)
    if amount is not None and amount > 0:
        return amount, "eastmoney_equity_event"
    return None, None


def roe_ttm_proxy(pb, pe_ttm):
    """Trailing earnings over period-end book equity. Losses retain their sign."""
    valid = np.isfinite(pb) & (pb > 0) & np.isfinite(pe_ttm) & (pe_ttm != 0)
    ratio = pb / pe_ttm.where(valid)
    return ratio.where(np.isfinite(ratio))


def align_fundamentals(bars, daily, reports, capital, *, disclosures=()):
    """One fundamental row per quoted stock-day. Never carry a daily valuation forward."""
    out = bars.loc[bars.raw_close.gt(0), ["market", "symbol", "date", "raw_close", "outstanding_share"]].copy()
    if out.empty:
        return FUNDAMENTALS_PIT_SCHEMA.empty_table()
    out = out.rename(columns={"date": "effective_date"}).sort_values("effective_date")
    days = [_day(d) for d in out.effective_date]
    out["effective_date"] = days
    out["available_at"] = [f"{d}T15:00:00+08:00" for d in days]
    valuations = {r["date"]: r for r in daily}
    dated = [valuations.get(d.isoformat(), {}) for d in days]
    for col in ("pe_ttm", "pb", "ps_ttm"):
        out[col] = pd.to_numeric([v.get(col) for v in dated], errors="coerce")
    pubs, history = _report_history(reports)
    issuer_pubs, issuer_periods = _report_history([dict(r, roe=None) for r in disclosures])
    periods, disclosures, roes, shares, floats = [], [], [], [], []
    total_history = _capital_history(capital)
    float_history = _capital_history(capital, "float_shares")
    for d, quote, original_float in zip(days, dated, out.outstanding_share):
        i = bisect_right(pubs, d) - 1
        period, pub, roe = history[i] if i >= 0 else (None, None, None)
        if period is None:
            j = bisect_right(issuer_pubs, d) - 1
            if j >= 0:
                period, pub, roe = issuer_periods[j]
        periods.append(period)
        disclosures.append(pub)
        roes.append(roe)
        total = quote.get("total_shares")
        shares.append(total if total and total > 0 else _capital_on(d, total_history))
        if pd.notna(original_float) and original_float > 0:
            floats.append(original_float)
        else:
            amount, _ = upstream_float_on(d, quote, float_history)
            floats.append(amount)
    out["report_date"] = periods
    out["report_pub_date"] = disclosures
    out["roe"] = pd.to_numeric(roes, errors="coerce")
    out["roe_ttm_proxy"] = roe_ttm_proxy(out.pb, out.pe_ttm)
    out["total_shares"] = pd.array(shares, dtype="Int64")
    out["total_mv"] = out.raw_close * out.total_shares
    out["circ_mv"] = out.raw_close * pd.array(floats, dtype="Float64")
    return pa.Table.from_pandas(out, schema=FUNDAMENTALS_PIT_SCHEMA, preserve_index=False)


def write_fundamentals(path, bars, start, end, client, provider, cache, *, source_map=None, share_inputs_by_symbol=None):
    tables = []
    selected = {}
    for symbol, group in bars.groupby("symbol", sort=True, observed=True):
        disclosures = []
        if client:
            choices = source_map[symbol] if source_map is not None else None
            data = fetch_inputs(symbol, start, end, client, provider, cache, stock_sources=choices,
                                share_inputs=share_inputs_by_symbol.get(symbol) if share_inputs_by_symbol else None,
                                used_sources=selected.setdefault(symbol, {}) if source_map is None else None)
            disclosures = load_disclosures(symbol, start, end, cache)
        else:
            data = ([], [], [])
        tables.append(align_fundamentals(group, *data, disclosures=disclosures))
    table = pa.concat_tables(tables).combine_chunks() if tables else FUNDAMENTALS_PIT_SCHEMA.empty_table()
    counts = {name: table.num_rows - table[name].null_count for name in
              ("total_mv", "circ_mv", "total_shares", "pe_ttm", "pb", "ps_ttm", "roe", "roe_ttm_proxy", "report_date", "report_pub_date")}
    audit = {"quoted_rows": table.num_rows, "non_null": counts}
    if selected:
        audit["sources"] = selected
    return atomic_write_parquet(path, table), audit
