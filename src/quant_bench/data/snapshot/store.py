"""Zero-network, point-in-time local snapshot reader and AKTools-compatible adapter."""
from __future__ import annotations

import json
import math
import threading
from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable, MissingCapability
from quant_bench.data import corporate_actions, suspensions
from quant_bench.data.policy import BARS, CALENDAR, FIELDS, SHANGHAI, TENCENT_BARS
from quant_bench.data.snapshot.corpus import RESEARCH_SOURCES, LocalResearchStore
from quant_bench.data.snapshot.schema import (
    REQUIRED_MARKET_FILES,
    SnapshotManifest,
    compute_snapshot_sha256,
    sha256_file,
)


def _to_date(value: date | datetime | pd.Timestamp | str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def metadata_through(frame: pd.DataFrame, cutoff: date) -> pd.DataFrame:
    """Date legacy seed rows from listing and publish delisting as its own event."""
    if frame.empty:
        return frame.copy()
    rows = frame.copy()
    if "name" in rows:
        rows["name"] = None  # This schema has no dated security-name source, including on legacy reads.
    effective = pd.to_datetime(rows.effective_date)
    listed = pd.to_datetime(rows.list_date)
    effective = effective.where(listed.isna() | (effective >= listed), listed)
    known = pd.to_datetime(rows.available_at, utc=True).dt.tz_convert(SHANGHAI)
    rows = rows.loc[(effective <= pd.Timestamp(cutoff)) & (known.dt.date <= cutoff)].copy()
    if rows.empty:
        return rows
    rows["effective_date"] = effective.loc[rows.index].dt.date
    moved = rows.effective_date > known.loc[rows.index].dt.date
    rows.loc[moved, "available_at"] = rows.loc[moved, "effective_date"].map(
        lambda d: datetime.combine(d, dt_time(9), SHANGHAI).isoformat())
    rows = rows.sort_values(["market", "symbol", "effective_date", "available_at"])
    delisted = pd.to_datetime(rows.delist_date)
    dated = rows.loc[delisted.notna() & (delisted <= pd.Timestamp(cutoff))
                     & (pd.to_datetime(rows.effective_date) <= delisted)].copy()
    # Even a legacy single seed row must produce a visible record on delisting day.
    events = dated.drop_duplicates(["market", "symbol"], keep="last").copy()
    moved = events.effective_date != events.delist_date
    events.loc[moved, "available_at"] = events.loc[moved, "delist_date"].map(
        lambda d: datetime.combine(d, dt_time(9), SHANGHAI).isoformat())
    events["effective_date"] = events.delist_date
    # A snapshot can begin after a historical security has already delisted.
    # Keep the first known record at its actual observation date in that case.
    past = rows.loc[delisted.notna() & (pd.to_datetime(rows.effective_date) > delisted)]
    past = past.drop_duplicates(["market", "symbol"], keep="first")
    keys = ["market", "symbol"]
    past = past.loc[~pd.MultiIndex.from_frame(past[keys]).isin(pd.MultiIndex.from_frame(events[keys]))]
    rows = rows.loc[delisted.isna() | (pd.to_datetime(rows.effective_date) < delisted)].copy()
    rows["delist_date"] = None
    return (pd.concat([rows, events, past], ignore_index=True)
            .sort_values(["market", "symbol", "effective_date", "available_at"])
            .drop_duplicates(["market", "symbol", "effective_date"], keep="last")
            .reset_index(drop=True))


class LocalSnapshotStore:
    """High-performance read-only point-in-time reader over a frozen versioned snapshot."""

    def __init__(
        self,
        snapshot_dir: str | Path,
        *,
        verify_hashes: bool = True,
        max_cutoff_date: date | str | None = None,
        research_corpus: str | Path | dict[str, Path] | None = None,
    ):
        self.root = Path(snapshot_dir).resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            view_path = self.root / "view_manifest.json"
            if view_path.is_file():
                manifest_path = view_path
            else:
                raise DataUnavailable(f"snapshot manifest not found under {self.root}")
        self.manifest_path = manifest_path
        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.manifest = SnapshotManifest.model_validate(raw_manifest)
        except Exception as exc:
            raise DataConflict(f"invalid snapshot manifest {manifest_path}: {exc}") from exc

        expected_digest = compute_snapshot_sha256(self.manifest.files)
        if expected_digest != self.manifest.snapshot_sha256:
            raise DataConflict(
                f"snapshot manifest digest mismatch: expected {expected_digest}, got {self.manifest.snapshot_sha256}"
            )

        if isinstance(research_corpus, dict):
            self._corpus_paths = research_corpus
        elif research_corpus is not None:
            self._corpus_paths = {None: Path(research_corpus).expanduser().resolve()}
        else:
            bundled = self.root / "research" / "research_corpus.sqlite"
            self._corpus_paths = {None: bundled} if bundled.is_file() else None
        for path in (self._corpus_paths or {}).values():
            if not Path(path).is_file():
                raise DataUnavailable(f"research corpus not found: {path}")

        required = REQUIRED_MARKET_FILES
        if self.manifest.schema_version == 1:
            required += ("market/corporate_actions.parquet",)
        for rel in required:
            if rel not in self.manifest.files or not (self.root / rel).is_file():
                raise DataUnavailable(f"snapshot missing required file: {rel}")

        if verify_hashes:
            self._verify_file_hashes()

        cutoff = _to_date(max_cutoff_date) if max_cutoff_date is not None else None
        if self.manifest.cutoff_date is not None:
            cutoff = min(cutoff, self.manifest.cutoff_date) if cutoff is not None else self.manifest.cutoff_date
        self.max_cutoff_date: date | None = cutoff

        self._lock = threading.Lock()
        self._calendars: dict[str, pd.DatetimeIndex] = {}
        self._corp_actions_by_symbol: dict[tuple[str, str], dict[pd.Timestamp, tuple[corporate_actions.Distribution, ...]]] | None = None
        self._corp_actions_raw_df: pd.DataFrame | None = None
        self._suspensions_index: dict[tuple[str, str], list[tuple[date, date, str]]] | None = None
        self._daily_halts: set[tuple[str, str, date]] = set()
        self._research_store = None
        self._research_handles = ExitStack()

    def _verify_file_hashes(self) -> None:
        for rel, entry in self.manifest.files.items():
            target = self.root / rel
            if not target.is_file():
                raise DataUnavailable(f"snapshot file missing: {rel}")
            actual_size = target.stat().st_size
            if actual_size != entry.bytes:
                raise DataConflict(f"snapshot file size mismatch for {rel}: {actual_size} != {entry.bytes}")
            actual_sha = sha256_file(target)
            if actual_sha != entry.sha256:
                raise DataConflict(f"snapshot checksum mismatch for {rel}")

    def close(self) -> None:
        with self._lock:
            self._research_handles.close()
            self._research_store = None

    def __enter__(self) -> LocalSnapshotStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def snapshot_id(self) -> str:
        return self.manifest.snapshot_id

    @property
    def snapshot_sha256(self) -> str:
        return self.manifest.snapshot_sha256

    @property
    def research_store(self) -> LocalResearchStore | dict[str, LocalResearchStore] | None:
        with self._lock:
            if self._research_store is None and self._corpus_paths is not None:
                cutoff = (datetime.combine(self.max_cutoff_date, dt_time.max, SHANGHAI)
                          if self.max_cutoff_date is not None else None)
                stores = {}
                with ExitStack() as handles:
                    for kind, path in self._corpus_paths.items():
                        db = handles.enter_context(closing(LocalResearchStore(path, max_cutoff=cutoff)))
                        if kind is None:
                            stores = db  # Legacy single-file corpus.
                        else:
                            stores.update(dict.fromkeys(RESEARCH_SOURCES[kind], db))
                    self._research_handles = handles.pop_all()
                self._research_store = stores
            return self._research_store

    def _check_date_bound(self, end: date) -> None:
        if self.max_cutoff_date is not None and end > self.max_cutoff_date:
            raise DataUnavailable(
                f"requested date {end} exceeds snapshot cutoff {self.max_cutoff_date}"
            )

    def calendar(self, market: str = "cn") -> pd.DatetimeIndex:
        with self._lock:
            if market not in self._calendars:
                filters = [("market", "==", market)]
                if self.max_cutoff_date is not None:
                    filters.append(("trade_date", "<=", self.max_cutoff_date))
                table = pq.read_table(
                    self.root / "market" / "calendar.parquet",
                    columns=["trade_date"],
                    filters=filters,
                )
                df = table.to_pandas()
                if df.empty:
                    raise DataUnavailable(f"no trading calendar for market={market}")
                days = pd.DatetimeIndex(pd.to_datetime(df["trade_date"])).normalize().sort_values()
                if days.has_duplicates:
                    raise DataConflict(f"duplicate trading calendar dates for market={market}")
                self._calendars[market] = days
            return self._calendars[market]

    def _ensure_corporate_actions(self) -> None:
        with self._lock:
            if self._corp_actions_by_symbol is not None:
                return
            filters = None
            if self.max_cutoff_date is not None:
                filters = [("ex_date", "<=", self.max_cutoff_date)]
            path = self.root / "market" / "corporate_actions.parquet"
            if not path.is_file():
                raise DataUnavailable("this snapshot does not include corporate actions")
            table = pq.read_table(path, filters=filters)
            df = table.to_pandas()
            self._corp_actions_raw_df = df
            mapping: dict[tuple[str, str], dict[pd.Timestamp, list[corporate_actions.Distribution]]] = defaultdict(
                lambda: defaultdict(list)
            )
            if not df.empty:
                for row in df.itertuples(index=False):
                    mkt = str(row.market)
                    sym = str(row.symbol)
                    ex = pd.Timestamp(row.ex_date).normalize()
                    rec = pd.Timestamp(row.record_date).normalize()
                    shares_dec = Decimal(str(row.shares_per_share))
                    raw_holder = getattr(row, "holder_shares_per_share", None)
                    holder_shares = None
                    if raw_holder is not None and pd.notna(raw_holder) and str(raw_holder) != "":
                        parsed_holder = Decimal(str(raw_holder))
                        if parsed_holder != shares_dec:
                            holder_shares = parsed_holder
                    dist = corporate_actions.Distribution(
                        record=rec,
                        cash=Decimal(str(row.cash_per_share)),
                        shares=shares_dec,
                        holder_shares=holder_shares,
                        pay_date=corporate_actions.optional_day(getattr(row, "pay_date", None)),
                        listing_date=corporate_actions.optional_day(getattr(row, "listing_date", None)),
                    )
                    mapping[(mkt, sym)][ex].append(dist)
            self._corp_actions_by_symbol = {
                key: {ex: tuple(evts) for ex, evts in by_ex.items()}
                for key, by_ex in mapping.items()
            }

    def _ensure_suspensions(self) -> None:
        with self._lock:
            if self._suspensions_index is not None:
                return
            filters = None
            if self.max_cutoff_date is not None:
                filters = [("start_date", "<=", self.max_cutoff_date)]
            table = pq.read_table(self.root / "market" / "suspensions.parquet", filters=filters)
            df = table.to_pandas()
            index: dict[tuple[str, str], list[tuple[date, date, str]]] = defaultdict(list)
            if not df.empty:
                for row in df.itertuples(index=False):
                    s_date = _to_date(row.start_date)
                    e_date = _to_date(row.end_date)
                    term = str(row.term)
                    index[(str(row.market), str(row.symbol))].append((s_date, e_date, term))
            daily_filters = [("suspended", "==", True)]
            if self.max_cutoff_date is not None:
                daily_filters.append(("date", "<=", self.max_cutoff_date))
            daily = pq.read_table(self.root / "market" / "market_daily.parquet",
                                  columns=["market", "symbol", "date"], filters=daily_filters)
            self._daily_halts = set(daily.to_pandas().itertuples(index=False, name=None))
            self._suspensions_index = dict(index)

    def confirmed_open_halt(self, symbol: str, day: date | pd.Timestamp | str, *, market: str = "cn") -> bool:
        target = _to_date(day)
        self._check_date_bound(target)
        self._ensure_suspensions()
        assert self._suspensions_index is not None
        if (market, symbol, target) in self._daily_halts:
            return True
        for start_d, end_d, term in self._suspensions_index.get((market, symbol), ()):
            if term not in {"停牌一天", "连续停牌"}:
                continue
            if term == "停牌一天" and target != start_d:
                continue
            if start_d <= target <= end_d:
                return True
        return False

    def load_market_panels(
        self,
        symbols: list[str] | tuple[str, ...],
        dates: pd.DatetimeIndex,
        *,
        research_price: str,
        portfolio: bool,
        market: str = "cn",
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Vectorized single-pass Parquet load returning exact (research_panel, execution_panel) matching Session."""
        if len(dates) == 0:
            raise DataUnavailable("empty trading date range")
        start_d = dates[0].date()
        end_d = dates[-1].date()
        self._check_date_bound(end_d)

        sym_list = list(symbols)
        need_cols = [
            "symbol",
            "date",
            "raw_open",
            "raw_high",
            "raw_low",
            "raw_close",
            "volume",
            "amount",
            "suspended",
            "source_row_missing",
        ]
        if research_price == "hfq":
            need_cols.extend(["hfq_open", "hfq_high", "hfq_low", "hfq_close", "hfq_factor"])
        if portfolio:
            need_cols.extend(["limit_up", "limit_down", "no_price_limit"])

        filters = [
            ("market", "==", market),
            ("symbol", "in", sym_list),
            ("date", ">=", start_d),
            ("date", "<=", end_d),
        ]
        table = pq.read_table(
            self.root / "market" / "market_daily.parquet",
            columns=need_cols,
            filters=filters,
        )
        df = table.to_pandas()
        if df.empty and not portfolio:
            raise DataUnavailable(f"no snapshot bars for symbols={sym_list[:3]} in {start_d}..{end_d}")

        if not df.empty:
            df["symbol"] = df["symbol"].astype(str)
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            if df.duplicated(subset=["symbol", "date"]).any():
                raise DataConflict("duplicate (symbol, date) rows in frozen snapshot")

        grouped = {sym: group for sym, group in df.groupby("symbol", sort=False, observed=True)}
        frames, controls = [], []
        for sym in sym_list:
            if not portfolio and sym not in grouped:
                raise DataUnavailable(f"no snapshot bars for {sym} in {start_d}..{end_d}")
            stock = grouped.get(sym, df.iloc[:0]).set_index("date").reindex(dates)
            prefix = "hfq" if research_price == "hfq" else "raw"
            prices = stock[[f"{prefix}_{f}" for f in ("open", "high", "low", "close")]].copy()
            prices.columns = ["open", "high", "low", "close"]
            prices["volume"] = stock.volume
            if stock.amount.notna().any():
                prices["amount"] = stock.amount
            halted = stock.suspended.eq(True)
            missing = stock.source_row_missing.ne(False)
            if research_price == "hfq":
                prices["hfq_factor"] = stock.hfq_factor
                active = prices.loc[~(halted | missing), "hfq_factor"]
                if self.manifest.provenance.get("hfq_source_overrides", {}).get(sym) == TENCENT_BARS:
                    active = active.dropna()
                if not portfolio and (active.isna().any() or (active <= 0).any()):
                    raise MissingCapability(f"{sym}: missing or invalid hfq_factor in snapshot")
            # A carried quote is not a tradable open or a valid return label.
            prices.loc[halted, list(FIELDS)] = np.nan
            if portfolio:
                trading = stock[["raw_open", "limit_up", "limit_down", "no_price_limit"]].copy()
                trading["suspended"] = halted
                trading["source_row_missing"] = missing
                controls.append(trading)
            frames.append(prices)

        def combine(frames):
            return pd.concat(frames, keys=sym_list, names=["symbol", "date"])
        return combine(frames), combine(controls) if portfolio else None

    def query_bars(
        self,
        symbol: str,
        start: date | str,
        end: date | str,
        columns: list[str] | tuple[str, ...],
        *,
        research_price: str = "hfq",
        market: str = "cn",
    ) -> pd.DataFrame:
        """Fast single-symbol point-in-time query for MCP get_data."""
        start_d, end_d = _to_date(start), _to_date(end)
        self._check_date_bound(end_d)
        prefix = "hfq_" if research_price == "hfq" else "raw_"
        col_map = {
            "open": prefix + "open",
            "high": prefix + "high",
            "low": prefix + "low",
            "close": prefix + "close",
            "volume": "volume",
            "amount": "amount",
            "turnover_rate": "turnover_rate",
            "outstanding_share": "outstanding_share",
        }
        if self.manifest.schema_version == 2 and {"turnover_rate", "outstanding_share"}.intersection(columns):
            raise DataUnavailable("price-volume snapshots do not include share counts or turnover rates")
        needed = [col_map[c] for c in columns if c != "vwap"]
        if "vwap" in columns:
            needed.extend(["amount", "volume"])
            if research_price == "hfq":
                needed.append("hfq_factor")
        pq_cols = ["date", "suspended", *dict.fromkeys(needed)]
        table = pq.read_table(
            self.root / "market" / "market_daily.parquet",
            columns=pq_cols,
            filters=[
                ("market", "==", market),
                ("symbol", "==", symbol),
                ("date", ">=", start_d),
                ("date", "<=", end_d),
            ],
        )
        df = table.to_pandas()
        if df.empty:
            return pd.DataFrame(columns=list(columns), index=pd.DatetimeIndex([], name="date"), dtype=float)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.set_index("date").sort_index()
        out = pd.DataFrame(index=df.index)
        for col in columns:
            if col == "vwap":
                out[col] = df.amount / df.volume.where(df.volume.gt(0))
                if research_price == "hfq":
                    out[col] *= df.hfq_factor
            else:
                out[col] = df[col_map[col]].astype(float)
            if col in FIELDS or col == "vwap":
                out.loc[df.suspended.eq(True), col] = np.nan
        return out

    # --- Point-in-time Phase-1 extension APIs ---

    def universe_members(self, universe: str, as_of_date: date | str) -> pd.DataFrame:
        """Return point-in-time universe constituents (and weights if available) on as_of_date."""
        target = _to_date(as_of_date)
        self._check_date_bound(target)
        path = self.root / "market" / "universe_membership.parquet"
        if not path.is_file():
            raise DataUnavailable("snapshot does not contain universe_membership.parquet")
        table = pq.read_table(
            path,
            filters=[
                ("universe", "==", universe),
                ("start_date", "<=", target),
                ("end_date", ">=", target),
            ],
        )
        members = table.to_pandas()
        if members.empty:
            return pd.DataFrame(columns=["symbol", "weight"])
        members["symbol"] = members["symbol"].astype(str)
        members = members[["symbol"]].drop_duplicates().sort_values("symbol").reset_index(drop=True)

        weights_path = self.root / "market" / "universe_weights.parquet"
        if weights_path.is_file():
            wt = pq.read_table(
                weights_path,
                filters=[("universe", "==", universe), ("date", "==", target)],
            ).to_pandas()
            if not wt.empty:
                wt["symbol"] = wt["symbol"].astype(str)
                members = members.merge(wt[["symbol", "weight"]], on="symbol", how="left")
        if "weight" not in members:
            members["weight"] = np.nan
        return members

    def stock_meta_as_of(self, symbols: list[str] | tuple[str, ...], as_of_date: date | str, *, market: str = "cn") -> pd.DataFrame:
        """Return latest stock metadata (industry, ST, listing info) with effective_date <= as_of_date."""
        target = _to_date(as_of_date)
        self._check_date_bound(target)
        path = self.root / "market" / "stock_meta_pit.parquet"
        if not path.is_file():
            raise DataUnavailable("snapshot does not contain stock_meta_pit.parquet")
        table = pq.read_table(
            path,
            filters=[
                ("market", "==", market),
                ("symbol", "in", list(symbols)),
                ("effective_date", "<=", target),
            ],
        )
        df = metadata_through(table.to_pandas(), target)
        df["symbol"] = df["symbol"].astype(str)
        df = df.drop_duplicates("symbol", keep="last")
        return df.set_index("symbol")

    def fundamentals_as_of(
        self,
        symbols: list[str] | tuple[str, ...],
        dates: pd.DatetimeIndex,
        *,
        fields: list[str] | None = None,
        market: str = "cn",
    ) -> pd.DataFrame:
        """Quarterly facts may carry forward. Quote-derived fields require an exact trading date."""
        if len(dates) == 0:
            return pd.DataFrame()
        end_d = dates.max().date()
        self._check_date_bound(end_d)
        path = self.root / "market" / "fundamentals_pit.parquet"
        if not path.is_file():
            raise DataUnavailable("snapshot does not contain fundamentals_pit.parquet")
        names = pq.read_schema(path).names
        trailing = "roe_ttm_proxy" if "roe_ttm_proxy" in names else "roe_ttm"
        wanted = fields or ["total_mv", "circ_mv", "pe_ttm", "pb", "ps_ttm", "roe", trailing]
        missing = (set(wanted) & {"roe_ttm", "roe_ttm_proxy"}).difference(names)
        physical = [f for f in wanted if f not in missing]
        table = pq.read_table(
            path,
            columns=["symbol", "effective_date", *physical],
            filters=[
                ("market", "==", market),
                ("symbol", "in", list(symbols)),
                ("effective_date", "<=", end_d),
            ],
        )
        df = table.to_pandas()
        for column in missing:
            df[column] = np.nan
        if df.empty:
            idx = pd.MultiIndex.from_product([list(symbols), dates], names=["symbol", "date"])
            return pd.DataFrame(index=idx, columns=wanted, dtype=float)
        df["symbol"] = df["symbol"].astype(str)
        df["effective_date"] = pd.to_datetime(df["effective_date"]).dt.normalize().astype("datetime64[ns]")
        df = df.sort_values(["effective_date", "symbol"]).drop_duplicates(["symbol", "effective_date"], keep="last")

        grid = pd.DataFrame(
            [(sym, pd.Timestamp(d)) for sym in symbols for d in dates],
            columns=["symbol", "date"],
        )
        grid["date"] = grid["date"].astype("datetime64[ns]")
        grid = grid.sort_values(["date", "symbol"])
        merged = pd.merge_asof(
            grid,
            df,
            left_on="date",
            right_on="effective_date",
            by="symbol",
            direction="backward",
            allow_exact_matches=True,
        )
        exact_fields = [f for f in wanted if f in {"total_mv", "circ_mv", "pe_ttm", "pb", "ps_ttm", "total_shares", "roe_ttm_proxy"}]
        merged.loc[merged["date"].ne(merged["effective_date"]), exact_fields] = np.nan
        return merged.set_index(["symbol", "date"])[wanted].sort_index()


class LocalSnapshotSkill:
    """Protocol-compatible adapter exposing LocalSnapshotStore via the legacy skill.fetch(name, params) interface."""

    concurrency = 1

    def __init__(self, store: LocalSnapshotStore, *, market: str = "cn"):
        self.store = store
        self.market = market

    def fetch(self, name: str, params: dict) -> list[dict]:
        if name == CALENDAR:
            days = self.store.calendar(self.market)
            return [{"trade_date": str(d.date())} for d in days]

        if name == BARS:
            symbol = params["symbol"]
            adjust = params.get("adjust", "")
            if adjust == "hfq-factor":
                filters = [("market", "==", self.market), ("symbol", "==", symbol)]
                if self.store.max_cutoff_date is not None:
                    filters.append(("date", "<=", self.store.max_cutoff_date))
                table = pq.read_table(
                    self.store.root / "market" / "market_daily.parquet",
                    columns=["date", "hfq_factor"],
                    filters=filters,
                )
                df = table.to_pandas().dropna(subset=["hfq_factor"]).sort_values("date")
                if df.empty:
                    return []
                # Emit initial date plus factor change dates
                changed = df["hfq_factor"].ne(df["hfq_factor"].shift())
                sub = df.loc[changed]
                return [
                    {"date": str(pd.Timestamp(r.date).date()), "hfq_factor": float(r.hfq_factor)}
                    for r in sub.itertuples(index=False)
                ]

            start_d = datetime.strptime(params["start_date"], "%Y%m%d").date()
            end_d = datetime.strptime(params["end_date"], "%Y%m%d").date()
            self.store._check_date_bound(end_d)
            prefix = "hfq_" if adjust == "hfq" else "raw_"
            cols = [
                "date",
                prefix + "open",
                prefix + "high",
                prefix + "low",
                prefix + "close",
                "volume",
                "amount",
                "limit_up",
                "limit_down",
                "no_price_limit",
                "suspended",
                "source_row_missing",
            ]
            table = pq.read_table(
                self.store.root / "market" / "market_daily.parquet",
                columns=cols,
                filters=[
                    ("market", "==", self.market),
                    ("symbol", "==", symbol),
                    ("date", ">=", start_d),
                    ("date", "<=", end_d),
                ],
            )
            df = table.to_pandas().sort_values("date")
            rows: list[dict] = []
            for r in df.itertuples(index=False):
                if bool(r.source_row_missing) or (adjust == "hfq" and bool(r.suspended)):
                    continue
                item = {
                    "date": str(pd.Timestamp(r.date).date()),
                    "open": None if pd.isna(getattr(r, prefix + "open")) else float(getattr(r, prefix + "open")),
                    "high": None if pd.isna(getattr(r, prefix + "high")) else float(getattr(r, prefix + "high")),
                    "low": None if pd.isna(getattr(r, prefix + "low")) else float(getattr(r, prefix + "low")),
                    "close": None if pd.isna(getattr(r, prefix + "close")) else float(getattr(r, prefix + "close")),
                    "volume": None if pd.isna(r.volume) else float(r.volume),
                }
                if not pd.isna(r.amount):
                    item["amount"] = float(r.amount)
                if adjust == "":
                    if not pd.isna(r.limit_up):
                        item["limit_up"] = float(r.limit_up)
                    if not pd.isna(r.limit_down):
                        item["limit_down"] = float(r.limit_down)
                    if bool(r.no_price_limit):
                        item["no_price_limit"] = True
                    if bool(r.suspended):
                        item["suspended"] = True
                rows.append(item)
            return rows

        if name == "stock_dividend_cninfo":
            code = str(params["symbol"]).zfill(6)
            self.store._ensure_corporate_actions()
            df = self.store._corp_actions_raw_df
            if df is None or df.empty:
                return []
            sub = df.loc[df["symbol"].astype(str).str.endswith(code)]
            rows = []
            for r in sub.itertuples(index=False):
                rows.append({
                    "实施方案公告日期": str(r.ann_date) if pd.notna(r.ann_date) else str(r.record_date),
                    "股权登记日": str(r.record_date),
                    "除权日": str(r.ex_date),
                    "派息日": str(r.pay_date) if pd.notna(getattr(r, "pay_date", None)) else None,
                    "股份到账日": str(r.share_credit_date) if pd.notna(getattr(r, "share_credit_date", None)) else None,
                    "红股上市日": str(r.listing_date) if pd.notna(getattr(r, "listing_date", None)) else None,
                    "报告时间": r.report_period or "",
                    "分红类型": r.dividend_type or "",
                    "派息比例": str(r.cash_per_10) if pd.notna(r.cash_per_10) else str(Decimal(str(r.cash_per_share)) * 10),
                    "送股比例": str(r.bonus_per_10) if pd.notna(r.bonus_per_10) else str(Decimal(str(r.shares_per_share)) * 10),
                    "转增比例": str(r.transfer_per_10) if pd.notna(r.transfer_per_10) else "0",
                })
            return rows

        if name == suspensions.REPORT:
            day = datetime.strptime(params["date"], "%Y%m%d").date()
            self.store._check_date_bound(day)
            self.store._ensure_suspensions()
            assert self.store._suspensions_index is not None
            rows = []
            for (mkt, sym), intervals in self.store._suspensions_index.items():
                if mkt != self.market:
                    continue
                exchange_label = "上交所主板" if sym.startswith("sh") else "深交所主板"
                for start_d, end_d, term in intervals:
                    if start_d <= day <= end_d:
                        rows.append({
                            "代码": sym[2:],
                            "所属市场": exchange_label,
                            "停牌时间": str(start_d),
                            "停牌截止时间": str(end_d),
                            "停牌期限": term,
                        })
            return rows

        raise DataUnavailable(f"unsupported local snapshot interface: {name}")
