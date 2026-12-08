"""Offline market data ingestor, build-time reconciler, and incremental updater."""
from __future__ import annotations

import gzip
import json
import math
import os
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable, MissingCapability
from quant_bench.data import corporate_actions, suspensions
from quant_bench.data.akshare_skill import data_proxy_env
from quant_bench.data.policy import BAOSTOCK_HFQ, BARS, CALENDAR, FIELDS, HFQ_SOURCE_OVERRIDES, SHANGHAI
from quant_bench.data.snapshot.store import metadata_through
from quant_bench.data.snapshot.schema import (
    CALENDAR_SCHEMA,
    MARKET_DAILY_SCHEMA,
    STOCK_META_PIT_SCHEMA,
    SUSPENSIONS_SCHEMA,
    UNIVERSE_MEMBERSHIP_SCHEMA,
    atomic_write_json,
    atomic_write_parquet,
)

# Explicit exchange-rule no-price-limit days (delisting consolidation day 1, relisting day 1).
# Under SSE/SZSE rules, delisting consolidation day 1 has no price limit, and subsequent
# delisting consolidation days use 10% on Main Board (20% on ChiNext/STAR) rather than ST 5%.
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

def _clean_value(v):
    if v is None or v == "NaT":
        return None
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _clean_rows(rows: list[dict]) -> list[dict]:
    return [{k: _clean_value(v) for k, v in row.items()} for row in rows]


def _df_to_records(df: pd.DataFrame) -> list[dict]:
    if df is None or df.empty:
        return []
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    return _clean_rows(out.astype(object).to_dict(orient="records"))


class DirectAKShareProvider:
    """Direct in-process AKShare fetcher for offline snapshot building (never used at evaluation runtime)."""

    def __init__(self, *, retries: int = 3, base_delay: float = 0.6):
        self.retries = retries
        self.base_delay = base_delay
        for k, v in data_proxy_env().items():
            os.environ[k] = v

    def fetch(self, name: str, params: dict) -> list[dict]:
        import akshare as ak

        fn = getattr(ak, name, None)
        if fn is None:
            raise DataUnavailable(f"akshare has no interface {name}")
        last_exc: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                df = fn(**params) if params else fn()
                return _df_to_records(df)
            except Exception as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(self.base_delay * attempt)
        raise DataUnavailable(f"akshare {name} failed after {self.retries} attempts: {type(last_exc).__name__}: {last_exc}") from last_exc


class _RawStageCache:
    """Per-key gzip JSON staging cache enabling resumable multi-hour offline builds."""

    def __init__(self, directory: Path, *, enabled: bool = True):
        self.directory = directory
        self.enabled = enabled
        if enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in key)
        return self.directory / f"{safe}.json.gz"

    def get_or_fetch(self, key: str, loader) -> list[dict]:
        if not self.enabled:
            return loader()
        path = self._path(key)
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                return _clean_rows(json.load(stream))
        rows = loader()
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump(rows, stream, ensure_ascii=False)
        tmp.replace(path)
        return rows


def _a_share_limit_ratio(symbol: str, day: date, is_st: bool = False) -> float:
    """SSE/SZSE/BSE regular daily price-limit ratio respecting board prefixes, reform dates, ST, and delisting consolidation."""
    if symbol.startswith("bj"):
        return 0.30
    if symbol.startswith(("sh688", "sh689")):
        return 0.20
    if symbol.startswith(("sz300", "sz301", "sz302")):
        if day >= date(2020, 8, 24):
            return 0.20
        return 0.05 if is_st else 0.10
    # Main Board: during delisting consolidation period (days after day 1), limit is 10% even if marked ST.
    delist_c_start = DELISTING_CONSOLIDATION_START.get(symbol)
    if delist_c_start is not None and day > delist_c_start:
        return 0.10
    # Effective 2026-07-06, SSE & SZSE raised Main Board ST/*ST price limits from 5% to 10%.
    if is_st and day < date(2026, 7, 6):
        return 0.05
    return 0.10


def _compute_no_price_limit_mask(
    symbol: str,
    dates: pd.DatetimeIndex,
    raw_present_dates: pd.DatetimeIndex,
    list_date: date | None,
) -> tuple[pd.Series, dict[str, int]]:
    """Identify days with no regular price limits: registration-based IPO first 5 days, legacy IPO day 1, and exchange special days."""
    mask = pd.Series(False, index=dates, dtype=bool)
    counts = {"ipo_days": 0, "exchange_event_days": 0}

    # 1. Explicit exchange special no-limit events (delisting consolidation day 1, relisting day 1)
    for ts in dates:
        d = ts.date()
        if (symbol, d) in EXCHANGE_NO_LIMIT_EVENTS:
            mask.loc[ts] = True
            counts["exchange_event_days"] += 1

    # 2. IPO no-regular-limit trading days (requires real list_date on or after first window date, or inferred when list_date is known)
    if list_date is not None and len(raw_present_dates) > 0:
        ipo_bars = raw_present_dates[raw_present_dates >= pd.Timestamp(list_date)]
        if len(ipo_bars) > 0 and ipo_bars[0].date() <= (list_date.fromordinal(list_date.toordinal() + 14)):
            # Registration-based 5-day no-limit regime:
            # - STAR Market (sh688/sh689): all IPOs
            # - ChiNext (sz300/sz301/sz302): IPOs listed on/after 2020-08-24
            # - Main Board (sh60/sz00): IPOs listed on/after 2023-04-10
            is_reg_5day = (
                symbol.startswith(("sh688", "sh689"))
                or (symbol.startswith(("sz300", "sz301", "sz302")) and list_date >= date(2020, 8, 24))
                or (symbol.startswith(("sh60", "sz00")) and list_date >= date(2023, 4, 10))
            )
            n_exempt = 5 if is_reg_5day else 1
            for ts in ipo_bars[:n_exempt]:
                if ts in mask.index and not mask.loc[ts]:
                    mask.loc[ts] = True
                    counts["ipo_days"] += 1

    return mask, counts


def _compute_price_limits(
    symbol: str,
    dates: pd.DatetimeIndex,
    references: pd.Series,
    is_st_series: pd.Series | None = None,
    no_limit_mask: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series]:
    ups, downs = [], []
    for day, ref in zip(dates, references):
        if no_limit_mask is not None and bool(no_limit_mask.loc[day]):
            ups.append(np.nan)
            downs.append(np.nan)
            continue
        if pd.isna(ref) or not math.isfinite(float(ref)) or float(ref) <= 0:
            ups.append(np.nan)
            downs.append(np.nan)
            continue
        is_st = bool(is_st_series.loc[day]) if is_st_series is not None and day in is_st_series.index else False
        ratio = Decimal(str(_a_share_limit_ratio(symbol, day.date(), is_st=is_st)))
        base = Decimal(str(round(float(ref), 4)))
        ups.append(float(corporate_actions.cents(base * (Decimal(1) + ratio))))
        downs.append(float(corporate_actions.cents(base * (Decimal(1) - ratio))))
    return pd.Series(ups, index=dates, dtype=float), pd.Series(downs, index=dates, dtype=float)


def _bars_to_frame(rows: list[dict], valid_dates: pd.DatetimeIndex) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(FIELDS), index=pd.DatetimeIndex([], name="date"), dtype=float)
    frame = pd.DataFrame(rows)
    if not {"date", *FIELDS}.issubset(frame.columns):
        raise DataUnavailable("missing required OHLCV columns")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"))).normalize()
    if frame.index.has_duplicates:
        frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame.loc[frame.index.isin(valid_dates)].sort_index()
    for col in FIELDS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for extra in ("amount", "limit_up", "limit_down"):
        if extra in frame.columns:
            frame[extra] = pd.to_numeric(frame[extra], errors="coerce")
    return frame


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


def confirmed_full_day_halts(source_missing, volume, amount, status, listed=None, delisted=None):
    """Some feeds repeat the previous close on a confirmed full-day halt."""
    no_trades = source_missing | (volume.eq(0) & amount.eq(0))
    confirmed = no_trades & pd.to_numeric(status, errors="coerce").eq(0)
    if listed is not None:
        confirmed &= confirmed.index >= pd.Timestamp(listed)
    if delisted is not None:
        confirmed &= confirmed.index < pd.Timestamp(delisted)
    return confirmed


def build_market_tables(
    *,
    provider,
    symbols: list[str],
    start_date: date,
    end_date: date,
    staging_dir: Path,
    membership_df: pd.DataFrame,
    market: str = "cn",
    workers: int = 4,
    resume: bool = True,
    on_reconcile_error: str = "raise",
    derive_price_limits: bool = True,
    fetch_suspensions: bool = True,
    use_baostock: bool | None = None,
    bs_client=None,
    enforce_price_limit_invariant: bool = True,
    progress_cb=None,
) -> dict:
    """Ingest, reconcile, audit, and compile all market Parquet tables into staging_dir/market/."""
    cache = _RawStageCache(staging_dir / "raw_cache", enabled=resume)
    bs_cache_dir = (staging_dir / "raw_cache") if resume else None

    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    notify("Fetching trading calendar...")
    cal_rows = cache.get_or_fetch(f"calendar_{market}", lambda: provider.fetch(CALENDAR, {}))
    all_days = pd.DatetimeIndex(pd.to_datetime([r["trade_date"] for r in cal_rows])).normalize().sort_values().unique()
    dates = all_days[(all_days >= pd.Timestamp(start_date)) & (all_days <= pd.Timestamp(end_date))]
    if len(dates) < 2:
        raise DataUnavailable(f"insufficient trading dates in {start_date}..{end_date}")

    # Include 30 prior trading days for opening reference & reconciliation audit
    prior_days = all_days[all_days < dates[0]][-30:]
    span = prior_days.append(dates)
    span_start_str = span[0].strftime("%Y%m%d")
    span_end_str = span[-1].strftime("%Y%m%d")

    enable_baostock = (
        use_baostock
        if use_baostock is not None
        else (market == "cn" and (bs_client is not None or isinstance(provider, DirectAKShareProvider)))
    )

    # Fetch BaoStock supplemental metadata (ipoDate/outDate) and daily fields (preclose/isST/tradestatus)
    bs_basics: dict[str, dict] = {}
    bs_daily_by_sym: dict[str, pd.DataFrame] = {}
    if enable_baostock and market == "cn":
        from quant_bench.data.builder.baostock_client import BaoStockClient

        own_bs = bs_client is None
        client = BaoStockClient() if own_bs else bs_client
        notify(f"Fetching BaoStock supplement (ipoDate, isST, preclose, tradestatus) for {len(symbols)} symbols...")
        try:
            for idx, sym in enumerate(symbols, start=1):
                try:
                    info = client.fetch_stock_basic(sym, cache_dir=bs_cache_dir)
                    if info:
                        bs_basics[sym] = info
                except Exception:
                    pass
                try:
                    bs_rows = client.fetch_daily_supplement(sym, span[0].date(), span[-1].date(), cache_dir=bs_cache_dir)
                    if bs_rows:
                        bdf = pd.DataFrame(bs_rows)
                        bdf.index = pd.DatetimeIndex(pd.to_datetime(bdf.pop("date"))).normalize()
                        if bdf.index.has_duplicates:
                            bdf = bdf[~bdf.index.duplicated(keep="last")]
                        bs_daily_by_sym[sym] = bdf.sort_index()
                except Exception:
                    pass
                if idx % 100 == 0 or idx == len(symbols):
                    notify(f"Fetched BaoStock supplement {idx}/{len(symbols)} symbols")
        finally:
            if own_bs:
                client.close()

    reconcile_audit: dict[str, object] = {
        "total_symbols": len(symbols),
        "hfq_source_overrides": {s: HFQ_SOURCE_OVERRIDES[s] for s in symbols if s in HFQ_SOURCE_OVERRIDES},
        "ok_symbols": 0,
        "quarantined_symbols": [],
        "failed_symbols": [],
        "on_reconcile_error": on_reconcile_error,
        "baostock_enabled": enable_baostock,
        "price_limit_audit": {
            "breached_days": 0,
            "breached_samples": [],
            "st_stock_days": 0,
            "no_limit_ipo_days": 0,
            "no_limit_exchange_event_days": 0,
            "preclose_override_days": 0,
        },
    }

    # BaoStock uses a single session. Read its quotes before starting the AKShare workers.
    bao_hfq = {}
    for sym in symbols:
        if HFQ_SOURCE_OVERRIDES.get(sym) != BAOSTOCK_HFQ:
            continue
        from .baostock_client import BaoStockClient

        with (nullcontext(bs_client) if bs_client is not None else BaoStockClient()) as client:
            bao_hfq[sym] = (
                cache.get_or_fetch(f"bars_hfq_baostock_{sym}_{span_start_str}_{span_end_str}",
                                   lambda: client.fetch_hfq_bars(sym, span[0].date(), span[-1].date())),
                cache.get_or_fetch(f"hfq_factor_baostock_{sym}_{span_end_str}",
                                   lambda: client.fetch_hfq_factors(sym, span[-1].date())),
            )

    def fetch_one_symbol(sym: str):
        raw_rows = cache.get_or_fetch(
            f"bars_raw_{sym}_{span_start_str}_{span_end_str}",
            lambda: provider.fetch(BARS, {"symbol": sym, "adjust": "", "start_date": span_start_str, "end_date": span_end_str}),
        )

        def fetch_dividends():
            if market != "cn":
                return []
            try:
                return provider.fetch("stock_dividend_cninfo", {"symbol": sym[2:]})
            except DataUnavailable as exc:
                if "KeyError" in str(exc) or isinstance(exc.__cause__, KeyError):
                    return []
                raise

        div_rows = cache.get_or_fetch(f"dividend_{sym}", fetch_dividends)
        if HFQ_SOURCE_OVERRIDES.get(sym) == BAOSTOCK_HFQ:
            hfq_rows, factor_rows = bao_hfq[sym]
        else:
            hfq_rows = cache.get_or_fetch(
                f"bars_hfq_{sym}_{span_start_str}_{span_end_str}",
                lambda: provider.fetch(BARS, {"symbol": sym, "adjust": "hfq", "start_date": span_start_str, "end_date": span_end_str}),
            )
            factor_rows = cache.get_or_fetch(
                f"hfq_factor_{sym}",
                lambda: provider.fetch(BARS, {"symbol": sym, "adjust": "hfq-factor"}),
            )
        return sym, raw_rows, hfq_rows, factor_rows, div_rows

    notify(f"Fetching daily bars, hfq factors, and corporate actions for {len(symbols)} symbols (workers={workers})...")
    raw_payloads = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(symbols)))) as pool:
        futures = {pool.submit(fetch_one_symbol, sym): sym for sym in symbols}
        done = 0
        for fut in as_completed(futures):
            sym = futures[fut]
            done += 1
            try:
                raw_payloads[sym] = fut.result()
            except Exception as exc:
                if on_reconcile_error == "raise":
                    raise
                reconcile_audit["failed_symbols"].append({"symbol": sym, "stage": "fetch", "error": str(exc)})
            if done % 50 == 0 or done == len(symbols):
                notify(f"Fetched {done}/{len(symbols)} symbols")

    daily_records: list[pd.DataFrame] = []
    missing_dates_set: set[date] = set()
    st_transitions_by_sym: dict[str, list[tuple[date, bool]]] = {}

    pl_audit = reconcile_audit["price_limit_audit"]
    for sym in symbols:
        if sym not in raw_payloads:
            continue
        _, raw_rows, hfq_rows, factor_rows, div_rows = raw_payloads[sym]
        try:
            raw_df = _bars_to_frame(raw_rows, span)
            hfq_df = _bars_to_frame(hfq_rows, span)
            if raw_df.empty and hfq_df.empty:
                reconcile_audit["failed_symbols"].append({"symbol": sym, "stage": "empty", "error": "no bars in span"})
                if on_reconcile_error == "raise":
                    raise DataUnavailable(f"no bars for {sym} in {span_start_str}..{span_end_str}")
                continue

            factors = None
            if factor_rows is not None:
                fac_df = pd.DataFrame(factor_rows)
                if fac_df.empty or not {"date", "hfq_factor"}.issubset(fac_df.columns):
                    raise DataUnavailable(f"{sym}: missing hfq-factor series")
                fac_df.index = pd.to_datetime(fac_df["date"]).dt.normalize()
                factors = pd.to_numeric(fac_df["hfq_factor"], errors="coerce").dropna().sort_index()
                if factors.index.has_duplicates:
                    factors = factors[~factors.index.duplicated(keep="last")]

            before = raw_df["close"].loc[raw_df.index < dates[0]].dropna()
            audit_dates = span[span > before.index.max()] if not before.empty else dates
            events = corporate_actions.distributions(sym, div_rows, audit_dates[0], audit_dates[-1])

            try:
                research_panel, exec_panel = corporate_actions.reconcile(
                    sym, audit_dates, raw_df, hfq_df, factors, events, portfolio=True
                )
                reconcile_audit["ok_symbols"] = int(reconcile_audit["ok_symbols"]) + 1
            except (DataConflict, MissingCapability) as exc:
                if factors is None or on_reconcile_error == "raise":
                    raise
                reconcile_audit["quarantined_symbols"].append(
                    {"symbol": sym, "error_type": type(exc).__name__, "reason": str(exc)}
                )
                factor_aligned = factors.reindex(raw_df.index, method="ffill")
                research_panel = hfq_df.assign(hfq_factor=factor_aligned, volume=raw_df["volume"]).reindex(audit_dates)
                if "amount" in raw_df:
                    research_panel["amount"] = raw_df["amount"].reindex(audit_dates)
                exec_panel = raw_df.reindex(audit_dates)
                factor_span = factors.reindex(span, method="ffill")
                prev_raw = raw_df["close"].loc[raw_df.index < audit_dates[0]].dropna()
                last_c = float(prev_raw.iloc[-1]) if not prev_raw.empty else None
                last_f = float(factor_span.loc[prev_raw.index[-1]]) if (not prev_raw.empty and pd.notna(factor_span.loc[prev_raw.index[-1]])) else None
                refs = []
                for d in audit_dates:
                    curr_f = factor_span.get(d, np.nan)
                    if last_c is not None:
                        if last_f is not None and pd.notna(curr_f) and curr_f > 0 and last_f > 0 and curr_f != last_f:
                            ref_val = float(corporate_actions.cents(Decimal(str(last_c)) * Decimal(str(last_f)) / Decimal(str(float(curr_f)))))
                        else:
                            ref_val = last_c
                        refs.append(ref_val)
                    else:
                        refs.append(np.nan)
                    if d in raw_df.index and pd.notna(raw_df.at[d, "close"]):
                        last_c = float(raw_df.at[d, "close"])
                        if pd.notna(curr_f) and curr_f > 0:
                            last_f = float(curr_f)
                exec_panel["reference"] = refs
                exec_panel["distributions"] = [tuple(events.get(d, ())) for d in audit_dates]
                exec_panel["source_row_missing"] = ~audit_dates.isin(raw_df.index)

            research_out = research_panel.loc[dates]
            exec_out = exec_panel.loc[dates].copy()
            raw_aligned = raw_df.reindex(dates)
            bs_df = bs_daily_by_sym.get(sym)
            bs_aligned = bs_df.reindex(dates) if bs_df is not None else None

            # Reconcile official exchange preclose from BaoStock (exact for differential dividends,
            # rights issues, and restructuring ex-rights formulas) and explicit EX_REFERENCE_OVERRIDES.
            ref_series = exec_out["reference"].astype(float).copy()
            src_missing = exec_out["source_row_missing"].fillna(True).astype(bool)
            if bs_aligned is not None and "preclose" in bs_aligned.columns:
                bs_pre = pd.to_numeric(bs_aligned["preclose"], errors="coerce")
                valid_override = (~src_missing) & bs_pre.notna() & (bs_pre > 0) & (
                    ref_series.isna() | ((bs_pre - ref_series).abs() > 0.005)
                )
                if valid_override.any():
                    ref_series.loc[valid_override] = bs_pre.loc[valid_override].round(2)
                    pl_audit["preclose_override_days"] = int(pl_audit["preclose_override_days"]) + int(valid_override.sum())
            for ts in dates:
                ovr = corporate_actions.EX_REFERENCE_OVERRIDES.get((sym, ts.date()))
                if ovr is not None and not bool(src_missing.loc[ts]):
                    if pd.isna(ref_series.loc[ts]) or abs(float(ref_series.loc[ts]) - float(ovr)) > 1e-6:
                        ref_series.loc[ts] = float(ovr)
                        pl_audit["preclose_override_days"] = int(pl_audit["preclose_override_days"]) + 1

            present_dates = dates[~src_missing]
            if len(present_dates) >= 2:
                first_present, last_present = present_dates[0], present_dates[-1]
                interior_missing = src_missing & (dates > first_present) & (dates < last_present)
                for d in dates[interior_missing]:
                    missing_dates_set.add(d.date())

            vol = exec_out["volume"].astype(float)
            amt = raw_aligned["amount"].astype(float) if "amount" in raw_aligned else pd.Series(np.nan, index=dates)
            hfq_fac = research_out["hfq_factor"].astype(float)

            # Daily point-in-time is_st series from BaoStock
            if bs_aligned is not None and "is_st" in bs_aligned.columns:
                is_st_series = bs_aligned["is_st"].ffill().fillna(False).astype(bool)
                pl_audit["st_stock_days"] = int(pl_audit["st_stock_days"]) + int((is_st_series & (~src_missing)).sum())
                # Record transitions for stock_meta_pit
                prev_st = None
                transitions: list[tuple[date, bool]] = []
                for ts, flag in is_st_series.items():
                    bflag = bool(flag)
                    if prev_st is None or bflag != prev_st:
                        transitions.append((ts.date(), bflag))
                        prev_st = bflag
                st_transitions_by_sym[sym] = transitions
            else:
                is_st_series = pd.Series(False, index=dates, dtype=bool)
                st_transitions_by_sym[sym] = [(start_date, False)]

            list_d = _parse_optional_date((bs_basics.get(sym) or {}).get("ipo_date"))
            if "no_price_limit" in raw_aligned:
                no_lim = raw_aligned["no_price_limit"].fillna(False).astype(bool)
            elif derive_price_limits and market == "cn":
                no_lim, nl_counts = _compute_no_price_limit_mask(sym, dates, raw_df.index, list_d)
                pl_audit["no_limit_ipo_days"] = int(pl_audit["no_limit_ipo_days"]) + nl_counts["ipo_days"]
                pl_audit["no_limit_exchange_event_days"] = (
                    int(pl_audit["no_limit_exchange_event_days"]) + nl_counts["exchange_event_days"]
                )
            else:
                no_lim = pd.Series(False, index=dates, dtype=bool)

            if "limit_up" in raw_aligned and raw_aligned["limit_up"].notna().any():
                lim_up = raw_aligned["limit_up"].astype(float)
                lim_dn = raw_aligned["limit_down"].astype(float) if "limit_down" in raw_aligned else pd.Series(np.nan, index=dates)
            elif derive_price_limits and market == "cn":
                lim_up, lim_dn = _compute_price_limits(sym, dates, ref_series, is_st_series=is_st_series, no_limit_mask=no_lim)
            else:
                lim_up = pd.Series(np.nan, index=dates, dtype=float)
                lim_dn = pd.Series(np.nan, index=dates, dtype=float)

            susp_col = (
                raw_aligned["suspended"].fillna(False).astype(bool)
                if "suspended" in raw_aligned
                else pd.Series(False, index=dates, dtype=bool)
            )

            if bs_aligned is not None and "tradestatus" in bs_aligned:
                delisted = _parse_optional_date((bs_basics.get(sym) or {}).get("out_date"))
                susp_col |= confirmed_full_day_halts(
                    src_missing, vol, amt, bs_aligned["tradestatus"], list_d, delisted
                )

            sym_df = pd.DataFrame({
                "market": market,
                "symbol": sym,
                "date": dates.date,
                "raw_open": exec_out["open"].astype(float).to_numpy(),
                "raw_high": exec_out["high"].astype(float).to_numpy(),
                "raw_low": exec_out["low"].astype(float).to_numpy(),
                "raw_close": exec_out["close"].astype(float).to_numpy(),
                "volume": vol.to_numpy(),
                "amount": amt.to_numpy(),
                "hfq_open": research_out["open"].astype(float).to_numpy(),
                "hfq_high": research_out["high"].astype(float).to_numpy(),
                "hfq_low": research_out["low"].astype(float).to_numpy(),
                "hfq_close": research_out["close"].astype(float).to_numpy(),
                "hfq_factor": hfq_fac.to_numpy(),
                "limit_up": lim_up.to_numpy(),
                "limit_down": lim_dn.to_numpy(),
                "no_price_limit": no_lim.to_numpy(),
                "suspended": susp_col.to_numpy(),
                "source_row_missing": src_missing.to_numpy(),
                "reference_close": ref_series.to_numpy(),
            })
            daily_records.append(sym_df)

        except DataConflict:
            raise
        except Exception as exc:
            if on_reconcile_error == "raise":
                raise
            reconcile_audit["failed_symbols"].append({"symbol": sym, "stage": "process", "error": str(exc)})

    if not daily_records:
        raise DataUnavailable("no valid market daily records built")

    daily_all = pd.concat(daily_records, ignore_index=True)
    daily_all = daily_all.sort_values(["market", "symbol", "date"]).reset_index(drop=True)

    # Build-time hard invariant check: traded prices must never breach stored price limits.
    if derive_price_limits and market == "cn":
        breach_mask = (
            (~daily_all["no_price_limit"])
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
                    "reference_close": float(r.reference_close),
                    "raw_open": float(r.raw_open),
                    "raw_low": float(r.raw_low),
                    "raw_high": float(r.raw_high),
                    "raw_close": float(r.raw_close),
                    "limit_down": float(r.limit_down),
                    "limit_up": float(r.limit_up),
                }
                for r in breached.head(30).itertuples(index=False)
            ]
            pl_audit["breached_samples"] = samples
            if enforce_price_limit_invariant:
                atomic_write_json(staging_dir / "price_limit_breaches.json", {
                    "breached_days": int(len(breached)),
                    "samples": samples,
                })
                preview = "; ".join(
                    f"{s['symbol']} {s['date']} (ref={s['reference_close']}, [{s['raw_low']},{s['raw_high']}] vs [{s['limit_down']},{s['limit_up']}])"
                    for s in samples[:8]
                )
                raise DataConflict(
                    f"price-limit build-time invariant failed: {len(breached)} breached stock-days found: {preview}"
                )

    # Fetch EastMoney suspension reports ONLY for interior-gap dates
    susp_rows: list[dict] = []
    susp_seen: set[tuple] = set()
    if fetch_suspensions and market == "cn" and missing_dates_set:
        sorted_missing = sorted(missing_dates_set)
        notify(f"Fetching suspension reports (stock_tfp_em) for {len(sorted_missing)} interior-gap dates (workers={workers})...")
        sym_set = set(daily_all["symbol"].unique())

        def fetch_one_tfp(d_obj: date):
            d_str = d_obj.strftime("%Y%m%d")
            try:
                return d_obj, cache.get_or_fetch(
                    f"tfp_{d_str}",
                    lambda ds=d_str: provider.fetch(suspensions.REPORT, {"date": ds}),
                )
            except Exception:
                return d_obj, []

        tfp_results: list[tuple[date, list[dict]]] = []
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(sorted_missing)))) as pool:
            futs = [pool.submit(fetch_one_tfp, d) for d in sorted_missing]
            done_tfp = 0
            for fut in as_completed(futs):
                tfp_results.append(fut.result())
                done_tfp += 1
                if done_tfp % 100 == 0 or done_tfp == len(sorted_missing):
                    notify(f"Fetched suspension reports {done_tfp}/{len(sorted_missing)} dates")

        for _d, rows in sorted(tfp_results, key=lambda x: x[0]):
            for r in rows:
                code = str(r.get("代码") or "").zfill(6)
                mkt_str = str(r.get("所属市场") or "")
                prefix = "sh" if mkt_str.startswith("上交所") else ("sz" if mkt_str.startswith("深交所") else "")
                sym = prefix + code
                if sym not in sym_set:
                    continue
                term = str(r.get("停牌期限") or "")
                if term not in {"停牌一天", "连续停牌"}:
                    continue
                s_raw = str(r.get("停牌时间") or "")[:10]
                e_raw = str(r.get("停牌截止时间") or "")[:10]
                try:
                    s_d = date.fromisoformat(s_raw)
                    e_d = date.fromisoformat(e_raw) if e_raw and e_raw != "None" else s_d
                except ValueError:
                    continue
                if term == "停牌一天":
                    e_d = s_d
                key = (market, sym, s_d, e_d, term)
                if key in susp_seen:
                    continue
                susp_seen.add(key)
                susp_rows.append({
                    "market": market,
                    "symbol": sym,
                    "start_date": s_d,
                    "end_date": e_d,
                    "term": term,
                    "reason": str(r.get("停牌原因") or ""),
                    "source": suspensions.REPORT,
                })

    # Point-in-time stock metadata (including real list_date, delist_date, and ST transitions)
    meta_rows: list[dict] = []
    for sym in sorted(daily_all["symbol"].unique()):
        info = bs_basics.get(sym) or {}
        list_d = _parse_optional_date(info.get("ipo_date"))
        delist_d = _parse_optional_date(info.get("out_date"))
        transitions = st_transitions_by_sym.get(sym) or [(start_date, False)]
        for eff_d, st_flag in transitions:
            meta_rows.append({
                "market": market,
                "symbol": sym,
                "available_at": datetime.combine(eff_d, dt_time(9, 0, 0), SHANGHAI).isoformat(),
                "effective_date": eff_d,
                "exchange": "SSE" if sym.startswith("sh") else ("SZSE" if sym.startswith("sz") else "BSE"),
                "list_date": list_d,
                "delist_date": delist_d,
                "is_st": bool(st_flag),
            })

    # Keep the reference price only for the limit audit above.
    daily_all = daily_all.drop(columns="reference_close")
    out_market = staging_dir / "market"
    out_market.mkdir(parents=True, exist_ok=True)
    files = {}

    cal_df = pd.DataFrame({"market": market, "trade_date": dates.date})
    files["market/calendar.parquet"] = atomic_write_parquet(
        out_market / "calendar.parquet", pa.Table.from_pandas(cal_df, schema=CALENDAR_SCHEMA, preserve_index=False)
    )
    files["market/market_daily.parquet"] = atomic_write_parquet(
        out_market / "market_daily.parquet", pa.Table.from_pandas(daily_all, schema=MARKET_DAILY_SCHEMA, preserve_index=False)
    )

    susp_df = pd.DataFrame(susp_rows, columns=[f.name for f in SUSPENSIONS_SCHEMA])
    if not susp_df.empty:
        susp_df = susp_df.sort_values(["market", "symbol", "start_date"]).reset_index(drop=True)
    files["market/suspensions.parquet"] = atomic_write_parquet(
        out_market / "suspensions.parquet",
        pa.Table.from_pandas(susp_df, schema=SUSPENSIONS_SCHEMA, preserve_index=False),
    )

    from quant_bench.data.builder.universe import truncate_delisted_members
    delist_dates = {sym: _parse_optional_date(info.get("out_date")) for sym, info in bs_basics.items()}
    mem_clean = truncate_delisted_members(membership_df, dates.date, delist_dates)
    if not mem_clean.empty:
        mem_clean = mem_clean.sort_values(["universe", "symbol", "start_date"]).reset_index(drop=True)
    files["market/universe_membership.parquet"] = atomic_write_parquet(
        out_market / "universe_membership.parquet",
        pa.Table.from_pandas(mem_clean, schema=UNIVERSE_MEMBERSHIP_SCHEMA, preserve_index=False),
    )

    meta_df = pd.DataFrame(meta_rows, columns=[f.name for f in STOCK_META_PIT_SCHEMA])
    if not meta_df.empty:
        meta_df = metadata_through(meta_df, end_date)
    files["market/stock_meta_pit.parquet"] = atomic_write_parquet(
        out_market / "stock_meta_pit.parquet",
        pa.Table.from_pandas(meta_df, schema=STOCK_META_PIT_SCHEMA, preserve_index=False),
    )

    atomic_write_json(staging_dir / "reconciliation_report.json", reconcile_audit)
    return {
        "files": files,
        "symbols_count": int(daily_all["symbol"].nunique()),
        "first_date": dates[0].date(),
        "last_date": dates[-1].date(),
        "weight_mode": "none",
        "reconciliation_audit": reconcile_audit,
    }
