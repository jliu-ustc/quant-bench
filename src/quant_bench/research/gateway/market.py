"""3-Tier PIT-Audited Market Gateway (Tier 0 Snapshot -> Tier 1 SQLite Cache -> Tier 2 External Adapter)."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
import uuid
from datetime import date, datetime, timezone
from typing import Any, Protocol

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.akshare_skill import data_proxy_env
from quant_bench.data.research_material import child_env
from quant_bench.data.snapshot.store import LocalSnapshotStore
from .auditor import (
    IngressAuditor,
    ValidatedCalendarQuery,
    ValidatedMarketBars,
    ValidatedSymbolMeta,
    ValidatedUniverseQuery,
)
from .cache import GatewayCache
from .config import AuditRejection, GatewayConfig
from .verifier import AuditLogger


class MarketUpstreamAdapter(Protocol):
    """Pluggable external market adapter (allows deterministic mock injection in tests)."""

    def fetch_bars(
        self,
        market: str,
        symbol: str,
        start: date,
        end: date,
        price_mode: str,
        timeout: float,
    ) -> tuple[list[dict], str]: ...

    def fetch_calendar(
        self,
        market: str,
        start: date,
        end: date,
        timeout: float,
    ) -> tuple[list[str], str]: ...


# ---- Host-Isolated External Fetchers (executed inside bounded subprocess) ----

def _fetch_cn_bars_sina(symbol: str, start: date, end: date, price_mode: str) -> tuple[list[dict], str]:
    import akshare as ak

    raw_df = ak.stock_zh_a_hist_sina(symbol=symbol, adjust="")
    if raw_df is None or raw_df.empty:
        return [], "ok"
    raw_df = raw_df.copy()
    raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.date
    raw_df = raw_df[(raw_df["date"] >= start) & (raw_df["date"] <= end)].sort_values("date")
    if raw_df.empty:
        return [], "ok"

    if price_mode == "hfq":
        hfq_df = ak.stock_zh_a_hist_sina(symbol=symbol, adjust="hfq")
        if hfq_df is None or hfq_df.empty:
            return [], "unavailable"
        hfq_df = hfq_df.copy()
        hfq_df["date"] = pd.to_datetime(hfq_df["date"]).dt.date
        hfq_df = hfq_df[(hfq_df["date"] >= start) & (hfq_df["date"] <= end)].sort_values("date")
        merged = pd.merge(
            hfq_df[["date", "open", "high", "low", "close", "volume", "amount"]],
            raw_df[["date", "close"]].rename(columns={"close": "raw_close"}),
            on="date",
            how="inner",
        )
        rows = []
        for r in merged.itertuples(index=False):
            fac = float(r.close) / float(r.raw_close) if float(r.raw_close) > 0 else None
            rows.append({
                "date": r.date.isoformat(),
                "open": round(float(r.open), 6),
                "high": round(float(r.high), 6),
                "low": round(float(r.low), 6),
                "close": round(float(r.close), 6),
                "volume": float(r.volume),
                "amount": float(r.amount) if pd.notna(r.amount) else None,
                "hfq_factor": round(fac, 8) if fac is not None else None,
                "limit_up": None,
                "limit_down": None,
                "no_price_limit": False,
                "suspended": float(r.volume) <= 0.0,
            })
        return rows, "ok"

    rows = []
    for r in raw_df.itertuples(index=False):
        rows.append({
            "date": r.date.isoformat(),
            "open": round(float(r.open), 6),
            "high": round(float(r.high), 6),
            "low": round(float(r.low), 6),
            "close": round(float(r.close), 6),
            "volume": float(r.volume),
            "amount": float(r.amount) if hasattr(r, "amount") and pd.notna(r.amount) else None,
            "hfq_factor": 1.0,
            "limit_up": None,
            "limit_down": None,
            "no_price_limit": False,
            "suspended": float(r.volume) <= 0.0,
        })
    return rows, "ok"


def _fetch_us_bars_yahoo(symbol: str, start: date, end: date, price_mode: str) -> tuple[list[dict], str]:
    yahoo_sym = symbol.replace(".", "-")
    # Fetch slightly wider start so we have split events up to today to reverse splits accurately
    p1 = int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp()) - 86400
    p2 = int(datetime.now(timezone.utc).timestamp()) + 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}"
    resp = requests.get(
        url,
        params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,splits"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=(6, 15),
    )
    if resp.status_code == 404:
        return [], "not_found"
    resp.raise_for_status()
    payload = resp.json()
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        return [], "not_found"
    res = results[0]
    ts_list = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    adj_list = (((res.get("indicators") or {}).get("adjclose") or [{}])[0]).get("adjclose") or []
    if not ts_list or not quote.get("close"):
        return [], "not_found"

    # Parse split events to recover exact unadjusted raw prices from Yahoo's split-adjusted quote
    splits_map = ((res.get("events") or {}).get("splits") or {})
    splits: list[tuple[date, float]] = []
    for ev in splits_map.values():
        d_s = datetime.fromtimestamp(int(ev["date"]), timezone.utc).date()
        num = float(ev.get("numerator", 1.0))
        den = float(ev.get("denominator", 1.0))
        if num > 0 and den > 0:
            splits.append((d_s, num / den))
    splits.sort()

    records = []
    for i, ts in enumerate(ts_list):
        d = datetime.fromtimestamp(int(ts), timezone.utc).date()
        if d < start or d > end:
            continue
        o = quote["open"][i] if i < len(quote.get("open", [])) else None
        h = quote["high"][i] if i < len(quote.get("high", [])) else None
        l = quote["low"][i] if i < len(quote.get("low", [])) else None
        c = quote["close"][i] if i < len(quote.get("close", [])) else None
        v = quote["volume"][i] if i < len(quote.get("volume", [])) else 0.0
        ac = adj_list[i] if i < len(adj_list) else c
        if c is None or ac is None or not math.isfinite(float(c)) or float(c) <= 0 or float(ac) <= 0:
            continue
        # Reverse splits occurring strictly AFTER date d to get exact historical raw price
        post_split_prod = 1.0
        for sd, ratio in splits:
            if sd > d:
                post_split_prod *= ratio
        raw_o = float(o) * post_split_prod if o is not None else float(c) * post_split_prod
        raw_h = float(h) * post_split_prod if h is not None else float(c) * post_split_prod
        raw_l = float(l) * post_split_prod if l is not None else float(c) * post_split_prod
        raw_c = float(c) * post_split_prod
        raw_v = float(v) / post_split_prod if v is not None and post_split_prod > 0 else 0.0
        records.append((d, raw_o, raw_h, raw_l, raw_c, raw_v, float(ac)))

    if not records:
        return [], "not_found"

    # Anchor HFQ at the first bar's raw close so all post-cutoff splits/dividends cancel out (zero PIT scale leak!).
    base_raw_c = records[0][4]
    base_adj_c = records[0][6]
    rows = []
    for d, raw_o, raw_h, raw_l, raw_c, raw_v, ac in records:
        hfq_c = base_raw_c * (ac / base_adj_c)
        hfq_factor = hfq_c / raw_c if raw_c > 0 else 1.0
        if price_mode == "hfq":
            o_out, h_out, l_out, c_out = raw_o * hfq_factor, raw_h * hfq_factor, raw_l * hfq_factor, hfq_c
        else:
            o_out, h_out, l_out, c_out = raw_o, raw_h, raw_l, raw_c
        rows.append({
            "date": d.isoformat(),
            "open": round(o_out, 6),
            "high": round(h_out, 6),
            "low": round(l_out, 6),
            "close": round(c_out, 6),
            "volume": round(raw_v, 4),
            "amount": None,
            "hfq_factor": round(hfq_factor, 8),
            "limit_up": None,
            "limit_down": None,
            "no_price_limit": True,
            "suspended": raw_v <= 0.0,
        })
    return rows, "ok"


def _fetch_us_bars_sina(symbol: str, start: date, end: date, price_mode: str) -> tuple[list[dict], str]:
    """Fallback for delisted/acquired US equities using Sina raw + exact multiplicative HFQ reconstruction."""
    import akshare as ak

    raw_df = ak.stock_us_hist_sina(symbol=symbol, adjust="")
    if raw_df is None or raw_df.empty:
        return [], "ok"
    raw_df = raw_df.copy()
    raw_df["date"] = pd.to_datetime(pd.to_datetime(raw_df["date"]).dt.date)
    for c in ("open", "high", "low", "close", "volume"):
        raw_df[c] = raw_df[c].astype(float)
    raw_df = raw_df[raw_df["close"] > 0].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if raw_df.empty:
        return [], "ok"

    # Reconstruct exact multiplicative HFQ from Sina's qfq-factor (split=f_new/f_old, div_post=(c_new-c_old)/f_new)
    hfq_mult = np.ones(len(raw_df), dtype=float)
    try:
        fac_df = ak.stock_us_hist_sina(symbol=symbol, adjust="qfq-factor")
        if fac_df is not None and len(fac_df) >= 2:
            fac_df = fac_df.copy()
            fac_df["date"] = pd.to_datetime(pd.to_datetime(fac_df["date"]).dt.date)
            fac_df["qfq_factor"] = fac_df["qfq_factor"].astype(float)
            fac_df["adjust"] = fac_df["adjust"].astype(float)
            fac_df = fac_df.sort_values("date", ascending=False).reset_index(drop=True)
            dates_arr = raw_df["date"].to_numpy()
            closes_arr = raw_df["close"].to_numpy()
            events = []
            for i in range(len(fac_df) - 1):
                ex_d = fac_df.loc[i, "date"]
                f_new, f_old = fac_df.loc[i, "qfq_factor"], fac_df.loc[i + 1, "qfq_factor"]
                c_new, c_old = fac_df.loc[i, "adjust"], fac_df.loc[i + 1, "adjust"]
                if f_new > 0 and f_old > 0:
                    events.append((ex_d, f_new / f_old, (c_new - c_old) / f_new))
            for ex_d, split, div_post in sorted(events, key=lambda x: x[0]):
                idx = int(np.searchsorted(dates_arr, ex_d.to_datetime64(), side="left"))
                if idx <= 0 or idx >= len(raw_df):
                    continue
                prev_c = closes_arr[idx - 1]
                if prev_c <= 0:
                    continue
                ref_c = prev_c / split - div_post
                if ref_c > 0 and div_post >= -1e-6 and (split * div_post / prev_c) <= 0.5:
                    m = prev_c / ref_c
                else:
                    m = split if split > 0 else 1.0
                hfq_mult[idx:] *= m
    except Exception:
        pass

    raw_df["hfq_factor"] = hfq_mult
    sub = raw_df[(raw_df["date"].dt.date >= start) & (raw_df["date"].dt.date <= end)]
    rows = []
    for r in sub.itertuples(index=False):
        fac = float(r.hfq_factor)
        mult = fac if price_mode == "hfq" else 1.0
        rows.append({
            "date": r.date.date().isoformat(),
            "open": round(float(r.open) * mult, 6),
            "high": round(float(r.high) * mult, 6),
            "low": round(float(r.low) * mult, 6),
            "close": round(float(r.close) * mult, 6),
            "volume": float(r.volume),
            "amount": None,
            "hfq_factor": round(fac, 8),
            "limit_up": None,
            "limit_down": None,
            "no_price_limit": True,
            "suspended": float(r.volume) <= 0.0,
        })
    return rows, "ok"


def _fetch_us_bars(symbol: str, start: date, end: date, price_mode: str) -> tuple[list[dict], str]:
    try:
        rows, status = _fetch_us_bars_yahoo(symbol, start, end, price_mode)
        if status == "ok" and rows:
            return rows, "ok"
    except Exception:
        pass
    # Fallback to Sina for delisted/acquired US equities
    return _fetch_us_bars_sina(symbol, start, end, price_mode)


def _fetch_calendar_external(market: str, start: date, end: date) -> tuple[list[str], str]:
    import akshare as ak

    if market == "cn":
        df = ak.tool_trade_date_hist_sina()
        days = sorted(
            d.isoformat()
            for d in pd.to_datetime(df["trade_date"]).dt.date
            if start <= d <= end
        )
        return days, "ok"

    # US trading calendar: try Yahoo ^GSPC first, fallback to Sina .INX
    try:
        p1 = int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp()) - 86400
        p2 = int(datetime(end.year, end.month, end.day, tzinfo=timezone.utc).timestamp()) + 86400
        resp = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC",
            params={"period1": p1, "period2": p2, "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=(6, 12),
        )
        if resp.ok:
            ts = ((resp.json().get("chart") or {}).get("result") or [{}])[0].get("timestamp") or []
            days = sorted({
                datetime.fromtimestamp(int(t), timezone.utc).date().isoformat()
                for t in ts
                if start <= datetime.fromtimestamp(int(t), timezone.utc).date() <= end
            })
            if days:
                return days, "ok"
    except Exception:
        pass

    inx = ak.index_us_daily_sina(symbol=".INX")
    days = sorted(
        d.isoformat()
        for d in pd.to_datetime(inx["date"]).dt.date
        if start <= d <= end
    )
    return days, "ok"


class TrainingMarket:
    """Use the evaluator's training panel for live runs, including pinned Harbor replays."""

    def __init__(self, session):
        self.session = session

    def fetch_bars(self, market, symbol, start, end, price_mode, timeout):
        from quant_bench.data.policy import FIELDS

        frame = self.session.partition("train").loc[symbol].loc[str(start):str(end), list(FIELDS)]
        rows = []
        for day, values in frame.iterrows():
            row = {key: None if pd.isna(value) else float(value) for key, value in values.items()}
            rows.append({"date": day.date().isoformat(), **row})
        return rows, "ok"

    def fetch_calendar(self, market, start, end, timeout):
        dates = self.session.partition("train").index.get_level_values("date").unique()
        return sorted(d.date().isoformat() for d in dates if start <= d.date() <= end), "ok"


class ExternalMarketAdapter:
    """Host-isolated external market adapter executing CN/US fetches in a bounded subprocess."""

    def __init__(self, *, cn_provider: str = "sina"):
        self.cn_provider = cn_provider

    def _run_subprocess(self, payload: list[Any], timeout: float) -> tuple[Any, str]:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "quant_bench.research.gateway.market"],
                input=json.dumps(payload),
                env={**child_env("market"), **data_proxy_env()},
                capture_output=True,
                text=True,
                check=True,
                timeout=timeout,
            )
            data, status = json.loads(proc.stdout)
            return data, status
        except subprocess.TimeoutExpired:
            return [], "timeout"
        except (subprocess.CalledProcessError, ValueError):
            return [], "unavailable"

    def fetch_bars(
        self,
        market: str,
        symbol: str,
        start: date,
        end: date,
        price_mode: str,
        timeout: float,
    ) -> tuple[list[dict], str]:
        return self._run_subprocess(
            ["bars", market, symbol, start.isoformat(), end.isoformat(), price_mode, self.cn_provider],
            timeout,
        )

    def fetch_calendar(
        self,
        market: str,
        start: date,
        end: date,
        timeout: float,
    ) -> tuple[list[str], str]:
        return self._run_subprocess(
            ["calendar", market, start.isoformat(), end.isoformat()],
            timeout,
        )


# ---- MarketGateway (3-Tier Cache-Through + Stage 4 Egress PIT Verifier) ----

class MarketGateway:
    """PIT-audited market data engine backed by Snapshot (Tier 0) -> SQLite Cache (Tier 1) -> External Adapter (Tier 2)."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        auditor: IngressAuditor,
        audit: AuditLogger,
        cache: GatewayCache | None = None,
        adapter: MarketUpstreamAdapter | None = None,
        stores: dict[str, LocalSnapshotStore] | None = None,
    ):
        self.config = config
        self.auditor = auditor
        self.audit = audit
        self.cache = cache
        self.adapter: MarketUpstreamAdapter = (
            adapter if adapter is not None else ExternalMarketAdapter(cn_provider=config.cn_upstream_provider)
        )
        self._owns_stores = stores is None
        self.stores: dict[str, LocalSnapshotStore] = {}
        if stores is not None:
            self.stores = dict(stores)
        else:
            for m, snap_path in config.snapshot_paths:
                max_cut = auditor.resolve_cutoff(None, market=m).date()
                self.stores[m] = LocalSnapshotStore(
                    snap_path,
                    verify_hashes=config.verify_snapshot_hashes,
                    max_cutoff_date=max_cut,
                )
        self._bar_handles: dict[str, dict] = {}

    def close(self) -> None:
        if self._owns_stores:
            for store in self.stores.values():
                store.close()
            self.stores.clear()
            self._owns_stores = False

    def _read_snapshot_bars(self, req: ValidatedMarketBars) -> list[dict] | None:
        store = self.stores.get(req.market)
        if store is None:
            return None
        prefix = "hfq_" if req.price_mode == "hfq" else "raw_"
        pq_cols = [
            "date",
            f"{prefix}open",
            f"{prefix}high",
            f"{prefix}low",
            f"{prefix}close",
            "volume",
            "amount",
            "hfq_factor",
            "limit_up",
            "limit_down",
            "no_price_limit",
            "suspended",
        ]
        table = pq.read_table(
            store.root / "market" / "market_daily.parquet",
            columns=pq_cols,
            filters=[
                ("market", "==", req.market),
                ("symbol", "==", req.symbol),
                ("date", ">=", req.start),
                ("date", "<=", min(req.end, req.cutoff_date)),
            ],
        )
        df = table.to_pandas()
        if df.empty:
            return [] if self.config.market_period else None
        df = df.sort_values("date").reset_index(drop=True)
        rows = []
        for r in df.itertuples(index=False):
            d_val = r.date.date() if hasattr(r.date, "date") else r.date
            def _opt_float(v):
                return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
            rows.append({
                "date": d_val.isoformat(),
                "open": _opt_float(getattr(r, f"{prefix}open")),
                "high": _opt_float(getattr(r, f"{prefix}high")),
                "low": _opt_float(getattr(r, f"{prefix}low")),
                "close": _opt_float(getattr(r, f"{prefix}close")),
                "volume": _opt_float(r.volume),
                "amount": _opt_float(r.amount),
                "hfq_factor": _opt_float(r.hfq_factor),
                "limit_up": _opt_float(r.limit_up),
                "limit_down": _opt_float(r.limit_down),
                "no_price_limit": bool(r.no_price_limit),
                "suspended": bool(r.suspended),
            })
        return rows

    def _verify_and_project_bars(self, raw_rows: list[dict], req: ValidatedMarketBars) -> list[dict]:
        """Stage 4 zero-trust egress verification: enforce date <= cutoff_date and clean values."""
        verified: list[dict] = []
        for row in raw_rows:
            if not isinstance(row, dict) or "date" not in row:
                continue
            try:
                d = date.fromisoformat(str(row["date"])[:10])
            except ValueError:
                continue
            if d > req.cutoff_date:
                self.audit.emit(
                    "audit_drop_pit_leak",
                    source=f"market:{req.market}",
                    symbol=req.symbol,
                    reason="pit_future_market_bar",
                    bar_date=d.isoformat(),
                    cutoff_date=req.cutoff_date.isoformat(),
                )
                continue
            if d < req.start or d > req.end:
                continue
            if self.config.members_by_day is not None and req.symbol not in self.config.members_by_day.get(d, ()):
                continue
            suspended = bool(row.get("suspended", False))
            close_v = row.get("close")
            if not suspended and (close_v is None or not math.isfinite(float(close_v)) or float(close_v) <= 0):
                self.audit.emit(
                    "audit_drop_invalid_bar",
                    source=f"market:{req.market}",
                    symbol=req.symbol,
                    bar_date=d.isoformat(),
                )
                continue
            out = {"date": d.isoformat()}
            for col in req.columns:
                out[col] = row.get(col)
            # Keep internal full fields on row copy for summary computation
            verified.append({"public": out, "full": row})
        verified.sort(key=lambda x: x["public"]["date"])
        return verified

    def get_market_bars(self, req: ValidatedMarketBars, *, timeout: float) -> dict:
        cache_params = {
            "start": req.start.isoformat(),
            "end": req.end.isoformat(),
            "price_mode": req.price_mode,
        }
        origin = "snapshot"
        status = "ok"
        raw_rows: list[dict] | None = None

        # Tier 0: Local frozen v2.0 Parquet snapshot
        snap_rows = self._read_snapshot_bars(req)
        if snap_rows is not None:
            raw_rows = snap_rows
            self.audit.emit(
                "audit_snapshot_hit",
                market=req.market,
                symbol=req.symbol,
                rows=len(snap_rows),
                cutoff_date=req.cutoff_date.isoformat(),
            )
        else:
            # Tier 1: Persistent SQLite market_cache
            if self.cache is not None and self.config.cache_mode != "refresh":
                cached = self.cache.get_market("bars", req.market, req.symbol, cache_params)
                if cached is not None:
                    raw_rows, status = cached
                    origin = "cache"
                    self.audit.emit(
                        "audit_cache_hit",
                        layer="market_bars",
                        market=req.market,
                        symbol=req.symbol,
                        rows=len(raw_rows),
                        cutoff_date=req.cutoff_date.isoformat(),
                    )

            # Tier 2: Audited host-isolated external market fetch
            if raw_rows is None:
                if self.config.cache_mode == "offline_only":
                    origin = "offline_miss"
                    status = "offline_miss"
                    raw_rows = []
                    self.audit.emit("audit_offline_miss", layer="market_bars", market=req.market, symbol=req.symbol)
                else:
                    started = time.monotonic()
                    fetched, status = self.adapter.fetch_bars(
                        req.market, req.symbol, req.start, req.end, req.price_mode, timeout
                    )
                    elapsed = round(time.monotonic() - started, 3)
                    origin = "upstream"
                    # Zero-trust verify BEFORE caching so no future rows ever enter cache!
                    pre_checked = [
                        r for r in fetched
                        if isinstance(r, dict) and "date" in r and str(r["date"])[:10] <= req.cutoff_date.isoformat()
                    ]
                    if len(pre_checked) < len(fetched):
                        self.audit.emit(
                            "audit_drop_pit_leak",
                            source=f"market:{req.market}",
                            symbol=req.symbol,
                            reason="pit_future_market_bar_before_cache",
                            dropped=len(fetched) - len(pre_checked),
                            cutoff_date=req.cutoff_date.isoformat(),
                        )
                    raw_rows = fetched
                    if self.cache is not None and status in ("ok", "partial") and pre_checked:
                        self.cache.put_market(
                            kind="bars",
                            market=req.market,
                            symbol=req.symbol,
                            params=cache_params,
                            cutoff_date=req.cutoff_date.isoformat(),
                            rows=pre_checked,
                            status=status,
                        )
                    self.audit.emit(
                        "audit_market_upstream_fetch",
                        market=req.market,
                        symbol=req.symbol,
                        raw_rows=len(fetched),
                        kept_rows=len(pre_checked),
                        status=status,
                        seconds=elapsed,
                    )

        verified = self._verify_and_project_bars(raw_rows or [], req)
        public_rows = [v["public"] for v in verified]
        full_rows = [v["full"] for v in verified]

        handle = uuid.uuid4().hex
        digest = hashlib.sha256(
            json.dumps(public_rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self._bar_handles[handle] = {
            "market": req.market,
            "symbol": req.symbol,
            "price_mode": req.price_mode,
            "start": req.start.isoformat(),
            "end": req.end.isoformat(),
            "cutoff_date": req.cutoff_date.isoformat(),
            "origin": origin,
            "full_rows": full_rows,
            "columns": req.columns,
            "sha256": digest,
        }

        page = public_rows[req.offset : req.offset + req.limit]
        next_offset = req.offset + req.limit if req.offset + req.limit < len(public_rows) else None
        self.audit.emit(
            "audit_allow_market",
            tool="get_market_bars",
            market=req.market,
            symbol=req.symbol,
            price_mode=req.price_mode,
            origin=origin,
            status=status,
            total_rows=len(public_rows),
            returned_rows=len(page),
            cutoff_date=req.cutoff_date.isoformat(),
            sha256=digest,
        )
        return {
            "result_id": handle,
            "market": req.market,
            "symbol": req.symbol,
            "price_mode": req.price_mode,
            "origin": origin,
            "status": status,
            "cutoff_date": req.cutoff_date.isoformat(),
            "total_rows": len(public_rows),
            "offset": req.offset,
            "next_offset": next_offset,
            "sha256": digest,
            "rows": page,
        }

    def aggregate_result(self, result_id: str, column: str, operation: str) -> dict:
        rec = self._bar_handles.get(result_id)
        if rec is None or column not in rec["columns"]:
            raise CandidateError("unknown result or column")
        if operation not in {"mean", "min", "max", "std", "count", "sum"}:
            raise CandidateError("unsupported aggregation")
        series = pd.Series([r.get(column) for r in rec["full_rows"]], dtype=float)
        value = float(series.agg(operation))
        return {"value": value if math.isfinite(value) else None}

    def compute_result(self, result_id: str, source: str) -> dict:
        from quant_bench.evaluation.execution import Worker

        rec = self._bar_handles.get(result_id)
        if rec is None:
            raise CandidateError("unknown result")
        if not isinstance(source, str) or len(source) > 8192:
            raise CandidateError("invalid computation")
        rows = [{c: r.get(c) for c in ("date", *rec["columns"])} for r in rec["full_rows"]]
        with Worker(source) as worker:
            answer = worker.call("compute", rows)
        if len(json.dumps(answer)) > 8192:
            raise CandidateError("summarize result within 8192 characters")
        return {"value": answer}

    def summarize_market_bars(self, result_id: Any) -> dict:
        if not isinstance(result_id, str) or result_id not in self._bar_handles:
            raise AuditRejection("REJECT_UNKNOWN_RESULT", "unknown market bars result_id", field_name="result_id")
        rec = self._bar_handles[result_id]
        rows = rec["full_rows"]
        if not rows:
            return {
                "result_id": result_id,
                "market": rec["market"],
                "symbol": rec["symbol"],
                "price_mode": rec["price_mode"],
                "row_count": 0,
                "cutoff_date": rec["cutoff_date"],
            }
        closes = [float(r["close"]) for r in rows if r.get("close") is not None and not r.get("suspended")]
        highs = [float(r["high"]) for r in rows if r.get("high") is not None and not r.get("suspended")]
        lows = [float(r["low"]) for r in rows if r.get("low") is not None and not r.get("suspended")]
        vols = [float(r["volume"]) for r in rows if r.get("volume") is not None and not r.get("suspended")]
        suspended_days = sum(1 for r in rows if r.get("suspended"))
        limit_up_hits = sum(
            1 for r in rows
            if r.get("limit_up") is not None and r.get("close") is not None
            and float(r["close"]) >= float(r["limit_up"]) - 1e-6
        )
        limit_down_hits = sum(
            1 for r in rows
            if r.get("limit_down") is not None and r.get("close") is not None
            and float(r["close"]) <= float(r["limit_down"]) + 1e-6
        )
        total_ret = (closes[-1] / closes[0] - 1.0) if len(closes) >= 2 and closes[0] > 0 else None
        ann_vol = None
        if len(closes) >= 3:
            rets = np.diff(closes) / np.array(closes[:-1], dtype=float)
            ann_vol = float(np.std(rets, ddof=1) * math.sqrt(252.0))
        return {
            "result_id": result_id,
            "market": rec["market"],
            "symbol": rec["symbol"],
            "price_mode": rec["price_mode"],
            "origin": rec["origin"],
            "cutoff_date": rec["cutoff_date"],
            "row_count": len(rows),
            "start_date": rows[0]["date"],
            "end_date": rows[-1]["date"],
            "first_close": round(closes[0], 6) if closes else None,
            "last_close": round(closes[-1], 6) if closes else None,
            "total_return": round(total_ret, 6) if total_ret is not None else None,
            "annualized_volatility": round(ann_vol, 6) if ann_vol is not None else None,
            "max_high": round(max(highs), 6) if highs else None,
            "min_low": round(min(lows), 6) if lows else None,
            "avg_volume": round(sum(vols) / len(vols), 2) if vols else None,
            "suspended_days": suspended_days,
            "limit_up_hits": limit_up_hits,
            "limit_down_hits": limit_down_hits,
        }

    def get_universe_members(self, req: ValidatedUniverseQuery) -> dict:
        store = self.stores.get(req.market)
        if store is None:
            raise DataUnavailable(
                f"PIT universe membership for market={req.market!r} requires a mounted local snapshot (never falls back to live lists)"
            )
        df = store.universe_members(req.universe, req.as_of_date)
        # Never expose future end_date intervals; return strictly the active symbols on as_of_date.
        symbols = sorted(df["symbol"].astype(str).tolist()) if not df.empty else []
        if self.config.universe is not None:
            symbols = [s for s in symbols if s in self.config.universe]
        if self.config.members_by_day is not None:
            active = self.config.members_by_day.get(req.as_of_date, ())
            symbols = [s for s in symbols if s in active]
        digest = hashlib.sha256(json.dumps(symbols).encode("utf-8")).hexdigest()
        self.audit.emit(
            "audit_allow_market",
            tool="get_universe_members",
            market=req.market,
            universe=req.universe,
            as_of_date=req.as_of_date.isoformat(),
            count=len(symbols),
            sha256=digest,
        )
        return {
            "market": req.market,
            "universe": req.universe,
            "as_of_date": req.as_of_date.isoformat(),
            "count": len(symbols),
            "symbols": symbols,
            "sha256": digest,
        }

    def get_trading_calendar(self, req: ValidatedCalendarQuery, *, timeout: float) -> dict:
        origin = "snapshot"
        status = "ok"
        raw_days: list[str] | None = None
        store = self.stores.get(req.market)
        if store is not None:
            cal = store.calendar(req.market)
            raw_days = [d.date().isoformat() for d in cal if req.start <= d.date() <= min(req.end, req.cutoff_date)]
        else:
            params = {"start": req.start.isoformat(), "end": req.end.isoformat()}
            if self.cache is not None and self.config.cache_mode != "refresh":
                cached = self.cache.get_market("calendar", req.market, "*", params)
                if cached is not None:
                    rows, status = cached
                    raw_days = [r["date"] for r in rows]
                    origin = "cache"
            if raw_days is None:
                if self.config.cache_mode == "offline_only":
                    raw_days, origin, status = [], "offline_miss", "offline_miss"
                else:
                    raw_days, status = self.adapter.fetch_calendar(req.market, req.start, req.end, timeout)
                    origin = "upstream"
                    safe_days = [d for d in raw_days if req.start.isoformat() <= d <= req.cutoff_date.isoformat()]
                    if self.cache is not None and status in ("ok", "partial") and safe_days:
                        self.cache.put_market(
                            kind="calendar",
                            market=req.market,
                            symbol="*",
                            params=params,
                            cutoff_date=req.cutoff_date.isoformat(),
                            rows=[{"date": d} for d in safe_days],
                            status=status,
                        )
                    raw_days = safe_days

        days = sorted(d for d in (raw_days or []) if req.start.isoformat() <= d <= min(req.end, req.cutoff_date).isoformat())
        self.audit.emit(
            "audit_allow_market",
            tool="get_trading_calendar",
            market=req.market,
            origin=origin,
            count=len(days),
            cutoff_date=req.cutoff_date.isoformat(),
        )
        return {
            "market": req.market,
            "origin": origin,
            "status": status,
            "start": req.start.isoformat(),
            "end": req.end.isoformat(),
            "cutoff_date": req.cutoff_date.isoformat(),
            "count": len(days),
            "dates": days,
        }

    def get_symbol_meta(self, req: ValidatedSymbolMeta) -> dict:
        store = self.stores.get(req.market)
        if store is None:
            raise DataUnavailable(
                f"PIT stock metadata for market={req.market!r} requires a mounted local snapshot (never falls back to live metadata)"
            )
        df = store.stock_meta_as_of(list(req.symbols), req.as_of_date, market=req.market)
        items: dict[str, dict] = {}
        for sym, row in df.iterrows():
            list_d = row.get("list_date")
            if pd.notna(list_d):
                list_date = list_d.date() if hasattr(list_d, "date") else date.fromisoformat(str(list_d)[:10])
                if list_date > req.as_of_date:
                    # Future IPO: never leak existence before listing!
                    self.audit.emit(
                        "audit_drop_pit_leak",
                        source=f"market:{req.market}",
                        symbol=str(sym),
                        reason="pit_future_ipo_meta",
                        as_of_date=req.as_of_date.isoformat(),
                    )
                    continue
                list_str = list_date.isoformat()
            else:
                list_str = None

            delist_d = row.get("delist_date")
            delist_str = None
            if pd.notna(delist_d):
                delist_date = delist_d.date() if hasattr(delist_d, "date") else date.fromisoformat(str(delist_d)[:10])
                # Stage 4 redaction: future delisting date MUST NOT be leaked!
                if delist_date <= req.as_of_date:
                    delist_str = delist_date.isoformat()

            eff_d = row.get("effective_date")
            eff_str = (eff_d.date() if hasattr(eff_d, "date") else date.fromisoformat(str(eff_d)[:10])).isoformat() if pd.notna(eff_d) else None

            items[str(sym)] = {
                "symbol": str(sym),
                "market": req.market,
                "exchange": None if pd.isna(row.get("exchange")) else str(row.get("exchange")),
                "list_date": list_str,
                "delist_date": delist_str,
                "is_st": bool(row.get("is_st", False)),
                "effective_date": eff_str,
            }
        self.audit.emit(
            "audit_allow_market",
            tool="get_symbol_meta",
            market=req.market,
            as_of_date=req.as_of_date.isoformat(),
            requested=len(req.symbols),
            returned=len(items),
        )
        return {
            "market": req.market,
            "as_of_date": req.as_of_date.isoformat(),
            "count": len(items),
            "metadata": items,
        }


if __name__ == "__main__":
    cmd = json.load(sys.stdin)
    try:
        if cmd[0] == "bars":
            _, market_arg, sym_arg, start_s, end_s, pm_arg, cn_prov = cmd
            s_d, e_d = date.fromisoformat(start_s), date.fromisoformat(end_s)
            if market_arg == "cn":
                out = _fetch_cn_bars_sina(sym_arg, s_d, e_d, pm_arg)
            else:
                out = _fetch_us_bars(sym_arg, s_d, e_d, pm_arg)
        elif cmd[0] == "calendar":
            _, market_arg, start_s, end_s = cmd
            out = _fetch_calendar_external(market_arg, date.fromisoformat(start_s), date.fromisoformat(end_s))
        else:
            out = ([], "unavailable")
    except Exception:
        out = ([], "unavailable")
    print(json.dumps(out, ensure_ascii=False))
