from __future__ import annotations
from pathlib import Path

# === Universe constituent alignment ===
"""Align historical index intervals with published changes and delistings."""
from datetime import date

import pandas as pd


def published_index_changes():
    """Verified published changes, including issues no longer in the current index."""
    import json

    source = Path(__file__).resolve().parent / "assets" / "index_changes.json"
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


# === A-share snapshot collector ===
"""Pure BaoStock single-source A-share market snapshot collector (schema_version=2).

All trading dates, historical index constituents, unadjusted & backward-adjusted (hfq)
OHLCV, backward adjustment factors, official exchange preclose, ST flags, listing /
delisting dates, and suspension flags come exclusively from BaoStock.

Concurrency is strictly serial (workers == 1) because the BaoStock Python SDK shares a
single process-global TCP socket session.
"""

import gzip
import importlib.metadata
import json
import math
import re
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.collect.corpus import build_research_corpus
from quant_bench.data.online_sources.baostock import BaoStockClient, to_bs_code
from quant_bench.data.snapshot.schema import (
    CALENDAR_SCHEMA,
    MARKET_DAILY_SCHEMA,
    SNAPSHOT_SCHEMA_VERSION,
    STOCK_META_PIT_SCHEMA,
    SUSPENSIONS_SCHEMA,
    UNIVERSE_MEMBERSHIP_SCHEMA,
    FileEntry,
    SnapshotCoverage,
    SnapshotManifest,
    atomic_write_json,
    atomic_write_parquet,
    compute_snapshot_sha256,
    normalize_symbol,
    sha256_file,
)
from quant_bench.data.snapshot.store import metadata_through
from quant_bench.data.snapshot.verify import verify_snapshot

SHANGHAI = ZoneInfo("Asia/Shanghai")
DEFAULT_UNIVERSE = "csi300+csi500"

# BaoStock SDK shares a single process-global TCP socket session and is NOT thread-safe.
# Concurrency MUST always be 1 (strictly serial); concurrent queries cause frame corruption,
# broken connections, or IP blacklisting (error 10001011).
BAOSTOCK_WORKERS = 1

# Official SSE/SZSE special no-price-limit days (delisting consolidation day 1 & relisting day 1)
EXCHANGE_NO_LIMIT_EVENTS: dict[tuple[str, date], str] = {
    ("sh600291", date(2022, 5, 17)): "delisting_consolidation_day1",
    ("sh600804", date(2025, 6, 10)): "delisting_consolidation_day1",
    ("sz002147", date(2022, 6, 1)): "delisting_consolidation_day1",
    ("sz002411", date(2023, 6, 19)): "delisting_consolidation_day1",
    ("sz300202", date(2022, 6, 13)): "delisting_consolidation_day1",
    ("sz300297", date(2023, 7, 10)): "delisting_consolidation_day1",
    ("sz300630", date(2025, 4, 28)): "delisting_consolidation_day1",
    ("sz000792", date(2021, 8, 10)): "resumption_after_relisting_day1",
}
DELISTING_CONSOLIDATION_START: dict[str, date] = {
    sym: d for (sym, d), reason in EXCHANGE_NO_LIMIT_EVENTS.items() if reason == "delisting_consolidation_day1"
}

def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _round_cents(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _parse_optional_date(val) -> date | None:
    if not val:
        return None
    s = str(val).strip()[:10]
    if not s or s.lower() in ("none", "nat"):
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _to_float(val) -> float:
    if val in (None, ""):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


class StageCache:
    """Simple gzip JSON cache for resumable BaoStock queries."""

    def __init__(self, directory: Path | None):
        self.directory = directory
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def get_or_fetch(self, key: str, loader):
        if self.directory is None:
            return loader()
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
        path = self.directory / f"{safe}.json.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                return json.load(stream)
        data = loader()
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump(data, stream, ensure_ascii=False)
        tmp.replace(path)
        return data


def fetch_trade_calendar(client: BaoStockClient, start_date: date, end_date: date, cache: StageCache) -> list[date]:
    rows = cache.get_or_fetch(
        f"bs_calendar_{start_date}_{end_date}",
        lambda: client._run_query(
            lambda bs: bs.query_trade_dates(start_date=start_date.isoformat(), end_date=end_date.isoformat())
        ),
    )
    days = sorted({date.fromisoformat(r[0][:10]) for r in rows if len(r) >= 2 and str(r[1]) == "1"})
    if not days:
        raise DataUnavailable(f"BaoStock returned no trading days for {start_date}..{end_date}")
    return days


def _date_range(start_date, end_date):
    start = date.fromisoformat(str(start_date))
    end = date.fromisoformat(str(end_date))
    if start > end:
        raise ValueError("Expected start_date <= end_date")
    return start, end


def _stock_symbol(symbol):
    raw = str(symbol).strip().lower()
    if not re.fullmatch(r"(?:(?:sh|sz|bj)\.?)?[0-9]{6}|[0-9]{6}\.(?:sh|sz|bj)", raw):
        raise ValueError(f"Expected one A-share stock code, got {symbol!r}")
    if "." in raw:
        exchange, digits = raw.split(".")
        raw = digits + exchange if exchange.isdigit() else exchange + digits
    code = normalize_symbol(raw, market="cn")
    if not re.fullmatch(r"(?:sh|sz|bj)[0-9]{6}", code):
        raise ValueError(f"Expected an exchange-qualified A-share code, got {symbol!r}")
    return code


def _index_members(index, trade_dates, client, cache_dir, apply_official_notices):
    if index not in {"csi300", "csi500"}:
        raise ValueError(f"Unsupported A-share index: {index}")
    frame = client.resolve_exact_index_membership(index, trade_dates, cache_dir=cache_dir)
    active = frame.loc[(frame.end_date >= trade_dates[0]) & (frame.start_date <= trade_dates[-1])].copy()
    if apply_official_notices:
        return align_constituent_changes(active, trade_dates, {}, published_index_changes())
    return active, []


def get_index_members(index, start_date, end_date) -> pd.DataFrame:
    """Return historical membership intervals for csi300 or csi500."""
    start, end = _date_range(start_date, end_date)
    index = str(index).strip().lower()
    with closing(BaoStockClient()) as client:
        days = fetch_trade_calendar(client, start, end, StageCache(None))
        members, _ = _index_members(index, days, client, None, True)
        return members


def resolve_universe(client, universe_spec, start_date, end_date, trade_dates, cache_dir,
                     *, apply_official_notices=True):
    tokens = [t.strip().lower() for t in universe_spec.replace(",", "+").split("+") if t.strip()]
    if not tokens:
        raise ValueError("universe_spec cannot be empty")
    if any(t in {"csi300", "csi500"} for t in tokens):
        if not all(t in {"csi300", "csi500"} for t in tokens):
            raise ValueError("Supply index names or explicit stock codes separately")
        frames, notices = [], []
        for index in dict.fromkeys(tokens):
            frame, applied = _index_members(index, trade_dates, client, cache_dir, apply_official_notices)
            frames.append(frame)
            notices.extend(applied)
        active = pd.concat(frames, ignore_index=True)
        return active, sorted(active.symbol.unique()), "point_in_time_baostock_exact", notices

    symbols = sorted({_stock_symbol(t) for t in tokens})
    membership = pd.DataFrame(
        [{"universe": "custom", "market": "cn", "symbol": sym, "start_date": start_date, "end_date": end_date}
         for sym in symbols]
    )
    return membership, symbols, "explicit_universe", []


def fetch_raw_bars(
    client: BaoStockClient, symbol: str, start_date: date, end_date: date, cache: StageCache
) -> list[dict]:
    """Fetch unadjusted daily OHLCV + amount + official preclose + tradestatus + isST."""
    fields = "date,open,high,low,close,preclose,volume,amount,tradestatus,isST"
    cols = fields.split(",")
    return cache.get_or_fetch(
        f"bs_raw_{symbol}_{start_date}_{end_date}",
        lambda: [
            dict(zip(cols, row, strict=True))
            for row in client._run_query(
                lambda bs: bs.query_history_k_data_plus(
                    to_bs_code(symbol),
                    fields,
                    start_date=start_date.isoformat(),
                    end_date=end_date.isoformat(),
                    frequency="d",
                    adjustflag="3",
                )
            )
        ],
    )


def fetch_hfq_bars(
    client: BaoStockClient, symbol: str, start_date: date, end_date: date, cache: StageCache
) -> list[dict]:
    return cache.get_or_fetch(
        f"bs_hfq_{symbol}_{start_date}_{end_date}",
        lambda: client.fetch_hfq_bars(symbol, start_date, end_date),
    )


def fetch_hfq_factors(
    client: BaoStockClient, symbol: str, end_date: date, cache: StageCache
) -> list[dict]:
    return cache.get_or_fetch(
        f"bs_factor_{symbol}_{end_date}",
        lambda: client.fetch_hfq_factors(symbol, end_date),
    )


def a_share_limit_ratio(symbol: str, day: date, is_st: bool = False) -> float:
    if symbol.startswith("bj"):
        return 0.30
    if symbol.startswith(("sh688", "sh689")):
        return 0.20
    if symbol.startswith(("sz300", "sz301", "sz302")):
        return 0.20 if day >= date(2020, 8, 24) else (0.05 if is_st else 0.10)
    delist_c_start = DELISTING_CONSOLIDATION_START.get(symbol)
    if delist_c_start is not None and day > delist_c_start:
        return 0.10
    if is_st and day < date(2026, 7, 6):
        return 0.05
    return 0.10


def compute_no_price_limit_mask(
    symbol: str,
    dates: pd.DatetimeIndex,
    traded_dates: pd.DatetimeIndex,
    list_date: date | None,
) -> tuple[pd.Series, dict[str, int]]:
    mask = pd.Series(False, index=dates, dtype=bool)
    counts = {"ipo_days": 0, "exchange_event_days": 0}

    for ts in dates:
        if (symbol, ts.date()) in EXCHANGE_NO_LIMIT_EVENTS:
            mask.loc[ts] = True
            counts["exchange_event_days"] += 1

    if list_date is not None and len(traded_dates) > 0:
        ipo_bars = traded_dates[traded_dates >= pd.Timestamp(list_date)]
        if len(ipo_bars) > 0 and ipo_bars[0].date() <= date.fromordinal(list_date.toordinal() + 14):
            is_reg_5day = (
                symbol.startswith(("sh688", "sh689"))
                or (symbol.startswith(("sz300", "sz301", "sz302")) and list_date >= date(2020, 8, 24))
                or (symbol.startswith(("sh60", "sz00")) and list_date >= date(2023, 4, 10))
            )
            for ts in ipo_bars[: (5 if is_reg_5day else 1)]:
                if ts in mask.index and not mask.loc[ts]:
                    mask.loc[ts] = True
                    counts["ipo_days"] += 1

    return mask, counts


def compute_price_limits(
    symbol: str,
    dates: pd.DatetimeIndex,
    ref_close: pd.Series,
    is_st_series: pd.Series | None = None,
    no_limit_mask: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    ups: list[float] = []
    downs: list[float] = []
    for ts, ref in zip(dates, ref_close):
        if (no_limit_mask is not None and bool(no_limit_mask.loc[ts])) or pd.isna(ref) or not math.isfinite(float(ref)) or float(ref) <= 0:
            ups.append(float("nan"))
            downs.append(float("nan"))
            continue
        is_st = bool(is_st_series.loc[ts]) if is_st_series is not None and ts in is_st_series.index else False
        ratio = Decimal(str(a_share_limit_ratio(symbol, ts.date(), is_st=is_st)))
        base = Decimal(str(round(float(ref), 4)))
        ups.append(_round_cents(base * (Decimal(1) + ratio)))
        downs.append(_round_cents(base * (Decimal(1) - ratio)))
    return pd.Series(ups, index=dates, dtype=float), pd.Series(downs, index=dates, dtype=float)


def confirmed_full_day_halts(source_missing, volume, amount, status, listed=None, delisted=None):
    """Identify full-day halts: missing quote or zero volume & amount with BaoStock tradestatus=0."""
    no_trades = source_missing | (volume.fillna(0.0).eq(0.0) & amount.fillna(0.0).eq(0.0))
    confirmed = no_trades & pd.to_numeric(status, errors="coerce").eq(0)
    if listed is not None:
        confirmed &= confirmed.index >= pd.Timestamp(listed)
    if delisted is not None:
        confirmed &= confirmed.index < pd.Timestamp(delisted)
    return confirmed


def collapse_suspension_intervals(symbol: str, dates: pd.DatetimeIndex, suspended_mask: pd.Series) -> list[dict]:
    rows: list[dict] = []
    susp_dates = [ts.date() for ts, flag in zip(dates, suspended_mask) if bool(flag)]
    if not susp_dates:
        return rows
    idx_map = {ts.date(): i for i, ts in enumerate(dates)}
    start_d = prev_d = susp_dates[0]
    for d in susp_dates[1:]:
        if idx_map[d] == idx_map[prev_d] + 1:
            prev_d = d
        else:
            rows.append(
                {
                    "market": "cn",
                    "symbol": symbol,
                    "start_date": start_d,
                    "end_date": prev_d,
                    "term": "停牌一天" if start_d == prev_d else "连续停牌",
                    "reason": "",
                    "source": "baostock_tradestatus",
                }
            )
            start_d = prev_d = d
    rows.append(
        {
            "market": "cn",
            "symbol": symbol,
            "start_date": start_d,
            "end_date": prev_d,
            "term": "停牌一天" if start_d == prev_d else "连续停牌",
            "reason": "",
            "source": "baostock_tradestatus",
        }
    )
    return rows


@dataclass
class _StockQuotes:
    daily: pd.DataFrame
    metadata: list[dict]
    delist_date: date | None
    suspensions: list[dict]
    st_days: int
    ipo_days: int
    exchange_event_days: int


def get_stock_quotes(symbol, start_date, end_date) -> pd.DataFrame:
    """Return one stock's daily rows over the requested trading dates."""
    sym = _stock_symbol(symbol)
    start, end = _date_range(start_date, end_date)
    cache = StageCache(None)
    with closing(BaoStockClient()) as client:
        days = fetch_trade_calendar(client, start, end, cache)
        dates = pd.DatetimeIndex(days)
        return _stock_quotes(sym, start, end, dates, client, cache, True).daily


def _stock_quotes(sym, start_d, end_d, dates, bs_client, cache, derive_price_limits):
    info = bs_client.fetch_stock_basic(sym, cache_dir=cache.directory) or {}
    list_d = _parse_optional_date(info.get("ipo_date"))
    delist_d = _parse_optional_date(info.get("out_date"))

    raw_rows = fetch_raw_bars(bs_client, sym, start_d, end_d, cache)
    hfq_rows = fetch_hfq_bars(bs_client, sym, start_d, end_d, cache)
    fac_rows = fetch_hfq_factors(bs_client, sym, end_d, cache)

    raw_df = pd.DataFrame(raw_rows)
    if not raw_df.empty:
        raw_df.index = pd.DatetimeIndex(pd.to_datetime(raw_df.pop("date"))).normalize()
        raw_df = raw_df[~raw_df.index.duplicated(keep="last")].sort_index()
    else:
        raw_df = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))

    hfq_df = pd.DataFrame(hfq_rows)
    if not hfq_df.empty:
        hfq_df.index = pd.DatetimeIndex(pd.to_datetime(hfq_df.pop("date"))).normalize()
        hfq_df = hfq_df[~hfq_df.index.duplicated(keep="last")].sort_index()
    else:
        hfq_df = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))

    raw_al = raw_df.reindex(dates)
    hfq_al = hfq_df.reindex(dates)

    raw_open = raw_al["open"].map(_to_float) if "open" in raw_al else pd.Series(np.nan, index=dates)
    raw_high = raw_al["high"].map(_to_float) if "high" in raw_al else pd.Series(np.nan, index=dates)
    raw_low = raw_al["low"].map(_to_float) if "low" in raw_al else pd.Series(np.nan, index=dates)
    raw_close = raw_al["close"].map(_to_float) if "close" in raw_al else pd.Series(np.nan, index=dates)
    preclose = raw_al["preclose"].map(_to_float) if "preclose" in raw_al else pd.Series(np.nan, index=dates)
    volume = raw_al["volume"].map(_to_float) if "volume" in raw_al else pd.Series(np.nan, index=dates)
    amount = raw_al["amount"].map(_to_float) if "amount" in raw_al else pd.Series(np.nan, index=dates)
    tradestatus = (
        pd.to_numeric(raw_al["tradestatus"], errors="coerce")
        if "tradestatus" in raw_al
        else pd.Series(np.nan, index=dates)
    )
    is_st_raw = raw_al["isST"].eq("1") if "isST" in raw_al else pd.Series(False, index=dates)

    hfq_open = hfq_al["open"].map(_to_float) if "open" in hfq_al else pd.Series(np.nan, index=dates)
    hfq_high = hfq_al["high"].map(_to_float) if "high" in hfq_al else pd.Series(np.nan, index=dates)
    hfq_low = hfq_al["low"].map(_to_float) if "low" in hfq_al else pd.Series(np.nan, index=dates)
    hfq_close = hfq_al["close"].map(_to_float) if "close" in hfq_al else pd.Series(np.nan, index=dates)

    if fac_rows:
        fdf = pd.DataFrame(fac_rows)
        fdf.index = pd.DatetimeIndex(pd.to_datetime(fdf["date"])).normalize()
        fser = pd.to_numeric(fdf["hfq_factor"], errors="coerce").dropna().sort_index()
        fser = fser[~fser.index.duplicated(keep="last")]
        all_idx = fser.index.union(dates).sort_values()
        hfq_factor = fser.reindex(all_idx).ffill().reindex(dates).fillna(1.0)
    else:
        hfq_factor = pd.Series(1.0, index=dates, dtype=float)

    src_missing = pd.Series(~dates.isin(raw_df.index), index=dates, dtype=bool)
    # The vendor can return a non-trading status record on the delisting
    # date with every quote field empty. It carries no market observation.
    if delist_d is not None:
        no_quote = raw_open.isna() & raw_high.isna() & raw_low.isna() & raw_close.isna()
        src_missing |= (dates >= pd.Timestamp(delist_d)) & tradestatus.eq(0) & no_quote & volume.fillna(0).eq(0) & amount.fillna(0).eq(0)
    suspended = confirmed_full_day_halts(src_missing, volume, amount, tradestatus, list_d, delist_d)
    hfq_factor = hfq_factor.where(~src_missing, np.nan)

    is_st_series = is_st_raw.where(~src_missing).ffill().fillna(False).astype(bool)
    st_days = int((is_st_series & (~src_missing) & (~suspended)).sum())
    meta_rows = []
    prev_st: bool | None = None
    for ts, flag in is_st_series.items():
        bflag = bool(flag)
        if prev_st is None or bflag != prev_st:
            meta_rows.append(
                {
                    "market": "cn",
                    "symbol": sym,
                    "available_at": datetime.combine(ts.date(), dt_time(9, 0, 0), SHANGHAI).isoformat(),
                    "effective_date": ts.date(),
                    "exchange": "SSE" if sym.startswith("sh") else ("SZSE" if sym.startswith("sz") else "BSE"),
                    "list_date": list_d,
                    "delist_date": delist_d,
                    "is_st": bflag,
                }
            )
            prev_st = bflag

    ref_close = preclose.round(2)
    if derive_price_limits:
        traded_idx = dates[(~src_missing) & (~suspended)]
        no_limit_mask, nl_counts = compute_no_price_limit_mask(sym, dates, traded_idx, list_d)
        limit_up, limit_down = compute_price_limits(sym, dates, ref_close, is_st_series, no_limit_mask)
        limit_up = limit_up.where(~src_missing, np.nan)
        limit_down = limit_down.where(~src_missing, np.nan)
    else:
        nl_counts = {"ipo_days": 0, "exchange_event_days": 0}
        no_limit_mask = pd.Series(False, index=dates, dtype=bool)
        limit_up = pd.Series(np.nan, index=dates, dtype=float)
        limit_down = pd.Series(np.nan, index=dates, dtype=float)

    daily = pd.DataFrame(
        {
            "market": "cn",
            "symbol": sym,
            "date": dates.date,
            "raw_open": raw_open.to_numpy(),
            "raw_high": raw_high.to_numpy(),
            "raw_low": raw_low.to_numpy(),
            "raw_close": raw_close.to_numpy(),
            "volume": volume.to_numpy(),
            "amount": amount.to_numpy(),
            "hfq_open": hfq_open.to_numpy(),
            "hfq_high": hfq_high.to_numpy(),
            "hfq_low": hfq_low.to_numpy(),
            "hfq_close": hfq_close.to_numpy(),
            "hfq_factor": hfq_factor.to_numpy(),
            "limit_up": limit_up.to_numpy(),
            "limit_down": limit_down.to_numpy(),
            "no_price_limit": no_limit_mask.to_numpy(),
            "suspended": suspended.to_numpy(),
            "source_row_missing": src_missing.to_numpy(),
        }
    )
    return _StockQuotes(daily, meta_rows, delist_d, collapse_suspension_intervals(sym, dates, suspended),
                        st_days, nl_counts["ipo_days"], nl_counts["exchange_event_days"])


def collect_snapshot(
    *,
    output_dir: str | Path,
    start_date: date | str,
    end_date: date | str,
    universe_spec: str = DEFAULT_UNIVERSE,
    snapshot_id: str | None = None,
    cache_dir: str | Path | None = None,
    workers: int = BAOSTOCK_WORKERS,
    overwrite: bool = False,
    apply_official_notices: bool = True,
    derive_price_limits: bool = True,
    enforce_price_limit_invariant: bool = True,
    with_corpus: bool = False,
    reuse_corpus_from: str | Path | None = None,
    corpus_sources: list[str] | None = None,
    corpus_seeds_path: Path | None = None,
    corpus_max_symbols: int | None = None,
    corpus_cctv_days: int = 30,
    corpus_fetch_pdfs: bool = False,
    parent_snapshot_sha256: str | None = None,
    verify: bool = True,
    client: BaoStockClient | None = None,
    progress_cb=None,
) -> dict:
    # Enforce single-threaded serial execution for BaoStock (never allow concurrent queries)
    if workers != 1:
        raise ValueError(
            f"BaoStock does not support concurrent queries (single global TCP socket); workers must be 1, got {workers}"
        )
    assert workers == 1, "BaoStock queries must run serially (workers == 1)"

    start_d = start_date if isinstance(start_date, date) else date.fromisoformat(str(start_date))
    end_d = end_date if isinstance(end_date, date) else date.fromisoformat(str(end_date))
    if start_d >= end_d:
        raise ValueError(f"start_date ({start_d}) must precede end_date ({end_d})")

    out_root = Path(output_dir).resolve()
    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_root} (pass --overwrite to replace)")
        shutil.rmtree(out_root)

    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)
        else:
            print(msg, flush=True)

    cdir = Path(cache_dir).resolve() if cache_dir else None
    cache = StageCache(cdir)
    own_client = client is None
    bs_client = BaoStockClient() if own_client else client

    try:
        notify(f"[1/5] Fetching trading calendar {start_d}..{end_d} from BaoStock...")
        trade_dates = fetch_trade_calendar(bs_client, start_d, end_d, cache)
        if len(trade_dates) < 2:
            raise DataUnavailable(f"BaoStock returned fewer than 2 trading days for {start_d}..{end_d}")
        dates = pd.DatetimeIndex(trade_dates)

        notify(f"[2/5] Resolving universe '{universe_spec}'...")
        membership_df, symbols, membership_mode, applied_notices = resolve_universe(
            bs_client,
            universe_spec,
            start_d,
            end_d,
            trade_dates,
            cdir,
            apply_official_notices=apply_official_notices,
        )
        notify(f"      Resolved {len(symbols)} symbols across {len(trade_dates)} trading days.")

        notify(f"[3/5] Fetching raw/hfq bars, factors, and metadata for {len(symbols)} symbols...")
        daily_frames: list[pd.DataFrame] = []
        susp_rows: list[dict] = []
        meta_rows: list[dict] = []
        delist_dates: dict[str, date | None] = {}
        pl_audit = {
            "breached_days": 0,
            "breached_samples": [],
            "no_limit_ipo_days": 0,
            "no_limit_exchange_event_days": 0,
            "st_stock_days": 0,
        }

        for idx, sym in enumerate(symbols, start=1):
            stock = _stock_quotes(sym, start_d, end_d, dates, bs_client, cache, derive_price_limits)
            daily_frames.append(stock.daily)
            meta_rows.extend(stock.metadata)
            delist_dates[sym] = stock.delist_date
            susp_rows.extend(stock.suspensions)
            pl_audit["st_stock_days"] += stock.st_days
            pl_audit["no_limit_ipo_days"] += stock.ipo_days
            pl_audit["no_limit_exchange_event_days"] += stock.exchange_event_days

            if idx % 100 == 0 or idx == len(symbols):
                notify(f"      Processed {idx}/{len(symbols)} symbols")

        notify("[4/5] Running price-limit invariant check and writing Parquet tables...")
        daily_all = pd.concat(daily_frames, ignore_index=True)
        daily_all = daily_all.sort_values(["market", "symbol", "date"]).reset_index(drop=True)

        if derive_price_limits:
            breach_mask = (
                (~daily_all["no_price_limit"])
                & (~daily_all["suspended"])
                & (~daily_all["source_row_missing"])
                & daily_all["limit_up"].notna()
                & daily_all["limit_down"].notna()
                & (
                    (daily_all["raw_high"] > daily_all["limit_up"] + 1e-6)
                    | (daily_all["raw_low"] < daily_all["limit_down"] - 1e-6)
                )
            )
            breached = daily_all.loc[breach_mask]
            pl_audit["breached_days"] = int(len(breached))
            if not breached.empty:
                samples = [
                    {
                        "symbol": str(r.symbol),
                        "date": str(r.date),
                        "raw_low": float(r.raw_low),
                        "raw_high": float(r.raw_high),
                        "limit_down": float(r.limit_down),
                        "limit_up": float(r.limit_up),
                    }
                    for r in breached.head(20).itertuples(index=False)
                ]
                pl_audit["breached_samples"] = samples
                if enforce_price_limit_invariant:
                    raise DataConflict(f"Price-limit invariant failed on {len(breached)} rows: {samples[:5]}")

        out_market = out_root / "market"
        out_market.mkdir(parents=True, exist_ok=True)
        files: dict[str, FileEntry] = {}

        cal_df = pd.DataFrame({"market": "cn", "trade_date": dates.date})
        files["market/calendar.parquet"] = atomic_write_parquet(
            out_market / "calendar.parquet",
            pa.Table.from_pandas(cal_df, schema=CALENDAR_SCHEMA, preserve_index=False),
        )
        files["market/market_daily.parquet"] = atomic_write_parquet(
            out_market / "market_daily.parquet",
            pa.Table.from_pandas(daily_all, schema=MARKET_DAILY_SCHEMA, preserve_index=False),
        )

        susp_df = pd.DataFrame(susp_rows, columns=[f.name for f in SUSPENSIONS_SCHEMA])
        if not susp_df.empty:
            susp_df = susp_df.sort_values(["market", "symbol", "start_date"]).reset_index(drop=True)
        files["market/suspensions.parquet"] = atomic_write_parquet(
            out_market / "suspensions.parquet",
            pa.Table.from_pandas(susp_df, schema=SUSPENSIONS_SCHEMA, preserve_index=False),
        )

        mem_clean = truncate_delisted_members(membership_df, dates.date, delist_dates)
        if not mem_clean.empty:
            mem_clean = mem_clean.sort_values(["universe", "symbol", "start_date"]).reset_index(drop=True)
        files["market/universe_membership.parquet"] = atomic_write_parquet(
            out_market / "universe_membership.parquet",
            pa.Table.from_pandas(mem_clean, schema=UNIVERSE_MEMBERSHIP_SCHEMA, preserve_index=False),
        )

        meta_df = pd.DataFrame(meta_rows, columns=[f.name for f in STOCK_META_PIT_SCHEMA])
        if not meta_df.empty:
            meta_df = metadata_through(meta_df, end_d)
        files["market/stock_meta_pit.parquet"] = atomic_write_parquet(
            out_market / "stock_meta_pit.parquet",
            pa.Table.from_pandas(meta_df, schema=STOCK_META_PIT_SCHEMA, preserve_index=False),
        )

        # Optional research corpus attachment (delegates cleanly to collaborator corpus builder)
        research_sources: list[str] = []
        research_docs = 0
        corpus_db = out_root / "research" / "research_corpus.sqlite"
        if with_corpus:
            corpus_res = build_research_corpus(
                db_path=corpus_db,
                symbols=symbols,
                start_date=start_d,
                end_date=end_d,
                sources=corpus_sources,
                seeds_path=corpus_seeds_path,
                max_symbols_for_text=corpus_max_symbols,
                max_cctv_days=corpus_cctv_days,
                fetch_pdfs=corpus_fetch_pdfs,
                progress_cb=progress_cb,
            )
            files["research/research_corpus.sqlite"] = corpus_res["file_entry"]
            research_sources = corpus_res["sources"]
            research_docs = corpus_res["docs_count"]
        elif reuse_corpus_from is not None:
            src_db = Path(reuse_corpus_from).resolve() / "research" / "research_corpus.sqlite"
            if not src_db.is_file():
                raise FileNotFoundError(f"reuse_corpus_from missing sqlite: {src_db}")
            corpus_db.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_db, corpus_db)
            con = sqlite3.connect(f"file:{corpus_db}?mode=ro&immutable=1", uri=True)
            try:
                research_docs = int(con.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                research_sources = sorted(
                    r[0] for r in con.execute("SELECT DISTINCT source FROM documents ORDER BY source").fetchall()
                )
            finally:
                con.close()
            files["research/research_corpus.sqlite"] = FileEntry(
                sha256=sha256_file(corpus_db), bytes=corpus_db.stat().st_size, rows=research_docs
            )

        manifest = SnapshotManifest(
            schema_version=SNAPSHOT_SCHEMA_VERSION,
            kind="snapshot",
            snapshot_id=snapshot_id or out_root.name,
            built_at_utc=datetime.now(timezone.utc).isoformat(),
            builder_version="2.0.0-baostock",
            source_versions={
                "baostock": _pkg_version("baostock"),
                "pandas": _pkg_version("pandas"),
                "pyarrow": _pkg_version("pyarrow"),
            },
            provenance={
                "data_source": "baostock_only",
                "universe_spec": universe_spec,
                "derive_price_limits": derive_price_limits,
                "hfq_source_overrides": {sym: "baostock_hfq" for sym in symbols},
                "applied_official_index_notices": applied_notices,
                "price_limit_audit": pl_audit,
            },
            coverage=SnapshotCoverage(
                markets=["cn"],
                universes=sorted(mem_clean["universe"].unique().tolist()) if not mem_clean.empty else [],
                symbols_count=len(symbols),
                first_date=dates[0].date(),
                last_date=dates[-1].date(),
                membership_mode=membership_mode,
                weight_mode="none",
                research_sources=research_sources,
                research_docs_count=research_docs,
                has_qlib_binary=False,
            ),
            parent_snapshot_sha256=parent_snapshot_sha256,
            files=files,
            snapshot_sha256=compute_snapshot_sha256(files),
        )
        atomic_write_json(out_root / "manifest.json", manifest.model_dump(mode="json"))

        verification = None
        if verify:
            notify("[5/5] Verifying snapshot integrity via verify_snapshot()...")
            verification = verify_snapshot(out_root, check_reconciliation=True)

        notify(
            f"Done! Snapshot '{manifest.snapshot_id}' written to {out_root} "
            f"(sha256={manifest.snapshot_sha256[:12]}..., symbols={len(symbols)}, dates={len(dates)})"
        )
        return {"manifest": manifest.model_dump(mode="json"), "verification": verification}
    finally:
        if own_client:
            bs_client.close()
