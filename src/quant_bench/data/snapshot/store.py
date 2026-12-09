"""Zero-network, point-in-time local snapshot reader and AKTools-compatible adapter."""
from __future__ import annotations

import json
import threading
from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import date, datetime, time as dt_time
from functools import cached_property
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable, MissingCapability
from quant_bench.data.session import BARS, CALENDAR, FIELDS, SHANGHAI, TENCENT_BARS
from quant_bench.data.snapshot.corpus import RESEARCH_SOURCES, LocalResearchStore
from quant_bench.data.snapshot.pools import pool_manifest, pool_paths, read_union
from quant_bench.data.snapshot.schema import (
    REQUIRED_MARKET_FILES,
    SnapshotManifest,
    compute_snapshot_sha256,
    sha256_file,
    market_table_dir,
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
    if frame["market"].nunique() > 1:
        return pd.concat([metadata_through(group, cutoff) for _, group in frame.groupby("market")],
                         ignore_index=True)
    timezone = ZoneInfo("America/New_York") if frame.market.iloc[0] == "us" else SHANGHAI
    rows = frame.copy()
    if "name" in rows:
        rows["name"] = None  # This schema has no dated security-name source, including on legacy reads.
    effective = pd.to_datetime(rows.effective_date)
    listed = pd.to_datetime(rows.list_date)
    effective = effective.where(listed.isna() | (effective >= listed), listed)
    known = pd.to_datetime(rows.available_at, utc=True).dt.tz_convert(timezone)
    rows = rows.loc[(effective <= pd.Timestamp(cutoff)) & (known.dt.date <= cutoff)].copy()
    if rows.empty:
        return rows
    rows["effective_date"] = effective.loc[rows.index].dt.date
    moved = rows.effective_date > known.loc[rows.index].dt.date
    rows.loc[moved, "available_at"] = rows.loc[moved, "effective_date"].map(
        lambda d: datetime.combine(d, dt_time(9), timezone).isoformat())
    rows = rows.sort_values(["market", "symbol", "effective_date", "available_at"])
    delisted = pd.to_datetime(rows.delist_date)
    dated = rows.loc[delisted.notna() & (delisted <= pd.Timestamp(cutoff))
                     & (pd.to_datetime(rows.effective_date) <= delisted)].copy()
    # Even a legacy single seed row must produce a visible record on delisting day.
    events = dated.drop_duplicates(["market", "symbol"], keep="last").copy()
    moved = events.effective_date != events.delist_date
    events.loc[moved, "available_at"] = events.loc[moved, "delist_date"].map(
        lambda d: datetime.combine(d, dt_time(9), timezone).isoformat())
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

    _pools = ()

    def __init__(
        self,
        snapshot_dir: str | Path,
        *,
        verify_hashes: bool = True,
        indices: tuple[str, ...] | None = None,
        max_cutoff_date: date | str | None = None,
        research_corpus: str | Path | dict[str, Path] | None = None,
    ):
        self.root = Path(snapshot_dir).resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            manifest_path = self.root / "view_manifest.json"
        paths = []
        if not manifest_path.is_file():
            paths = pool_paths(self.root, indices)
            if len(paths) == 1:
                self.root = paths[0].resolve()
                manifest_path = self.root / "manifest.json"
        if manifest_path.is_file():
            self.manifest_path = manifest_path
            try:
                raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.manifest = SnapshotManifest.model_validate(raw_manifest)
            except Exception as exc:
                raise DataConflict(f"invalid snapshot manifest {manifest_path}: {exc}") from exc
            if compute_snapshot_sha256(self.manifest.files) != self.manifest.snapshot_sha256:
                raise DataConflict(f"snapshot manifest digest mismatch at {manifest_path}")
            for rel in REQUIRED_MARKET_FILES:
                if rel not in self.manifest.files or not self.file_path(rel).is_file():
                    raise DataUnavailable(f"snapshot missing required file: {rel}")
            if verify_hashes:
                self._verify_file_hashes()
        else:
            if not paths:
                raise DataUnavailable(f"snapshot manifest not found under {self.root}")
            self._pools = tuple(LocalSnapshotStore(p, verify_hashes=verify_hashes) for p in paths)
            self.manifest_path = None
            self.manifest = pool_manifest(self._pools)

        if isinstance(research_corpus, dict):
            self._corpus_paths = research_corpus
        elif research_corpus is not None:
            self._corpus_paths = {None: Path(research_corpus).expanduser().resolve()}
        else:
            bundled = self.root / "research" / "research_corpus.sqlite"
            typed = {kind: self.root / f"research/{kind}.sqlite" for kind in RESEARCH_SOURCES
                     if f"research/{kind}.sqlite" in self.manifest.files}
            self._corpus_paths = typed or ({None: bundled} if bundled.is_file() else None)
        for path in (self._corpus_paths or {}).values():
            if not Path(path).is_file():
                raise DataUnavailable(f"research corpus not found: {path}")

        cutoff = _to_date(max_cutoff_date) if max_cutoff_date is not None else None
        if self.manifest.cutoff_date is not None:
            cutoff = min(cutoff, self.manifest.cutoff_date) if cutoff is not None else self.manifest.cutoff_date
        self.max_cutoff_date: date | None = cutoff

        self._lock = threading.Lock()
        self._calendars: dict[str, pd.DatetimeIndex] = {}
        self._suspensions_index: dict[tuple[str, str], list[tuple[date, date, str]]] | None = None
        self._daily_halts: set[tuple[str, str, date]] = set()
        self._research_handles = ExitStack()
        self._research_store = None

    @cached_property
    def market_dir(self) -> Path:
        return market_table_dir(self.root)

    def file_path(self, relative: str) -> Path:
        if relative.startswith("market/"):
            return self.market_dir / relative.removeprefix("market/")
        return self.root / relative

    def has_market_table(self, name):
        if self._pools:
            return any(s.has_market_table(name) for s in self._pools)
        if name == "vwap_supplement.parquet":
            return "market/" + name in self.manifest.files
        return (self.market_dir / name).is_file()

    def read_market_table(self, name, *, columns=None, filters=None):
        if self._pools:
            return read_union(self._pools, name, columns, filters)
        return pq.read_table(self.market_dir / name, columns=columns, filters=filters)

    def _verify_file_hashes(self) -> None:
        for rel, entry in self.manifest.files.items():
            target = self.file_path(rel)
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
                cutoff = (
                    datetime.combine(self.max_cutoff_date, dt_time.max,
                                     ZoneInfo("America/New_York") if self.manifest.coverage.markets == ["us"] else SHANGHAI)
                    if self.max_cutoff_date is not None
                    else None
                )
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
                table = self.read_market_table(
                    "calendar.parquet",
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

    def _ensure_suspensions(self) -> None:
        with self._lock:
            if self._suspensions_index is not None:
                return
            filters = None
            if self.max_cutoff_date is not None:
                filters = [("start_date", "<=", self.max_cutoff_date)]
            table = self.read_market_table("suspensions.parquet", filters=filters)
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
            daily = self.read_market_table("market_daily.parquet",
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

    def _raw_vwap(self, daily: pd.DataFrame, filters: list) -> pd.Series:
        """Keep the original quotient wherever available. Never infer turnover from another feed."""
        traded = daily.volume.gt(0) & ~daily.suspended
        raw = daily.amount / daily.volume.where(traded)
        if not self.has_market_table("vwap_supplement.parquet"):
            return raw
        gaps = traded & daily.amount.isna()
        if gaps.any():
            supplement = self.read_market_table("vwap_supplement.parquet", filters=filters).to_pandas()
            if not supplement.empty:
                # Both reads use the same single-market predicate.
                keys = ["symbol", "date"]
                lookup = supplement.set_index(keys, verify_integrity=True).raw_vwap
                idx = pd.MultiIndex.from_frame(daily.loc[gaps, keys])
                raw.loc[gaps] = lookup.reindex(idx).to_numpy()
        return raw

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
        table = self.read_market_table(
            "market_daily.parquet",
            columns=need_cols,
            filters=filters,
        )
        df = table.to_pandas()
        if self.has_market_table("vwap_supplement.parquet"):
            df["raw_vwap"] = self._raw_vwap(df, filters)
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
            if "raw_vwap" in stock:
                prices["raw_vwap"] = stock.raw_vwap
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
        """Read a single symbol within the snapshot cutoff."""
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
        if {"turnover_rate", "outstanding_share"}.intersection(columns):
            raise DataUnavailable("price-volume snapshots do not include share counts or turnover rates")
        needed = [col_map[c] for c in columns if c != "vwap"]
        if "vwap" in columns:
            needed.extend(["symbol", "amount", "volume"])
            if research_price == "hfq":
                needed.append("hfq_factor")
        pq_cols = ["date", "suspended", *dict.fromkeys(needed)]
        filters = [
            ("market", "==", market),
            ("symbol", "==", symbol),
            ("date", ">=", start_d),
            ("date", "<=", end_d),
        ]
        table = self.read_market_table(
            "market_daily.parquet", columns=pq_cols, filters=filters
        )
        df = table.to_pandas()
        if df.empty:
            return pd.DataFrame(columns=list(columns), index=pd.DatetimeIndex([], name="date"), dtype=float)
        if "vwap" in columns:
            df["raw_vwap"] = self._raw_vwap(df, filters)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.set_index("date").sort_index()
        out = pd.DataFrame(index=df.index)
        for col in columns:
            if col == "vwap":
                out[col] = df.raw_vwap
                if research_price == "hfq":
                    out[col] *= df.hfq_factor
            else:
                out[col] = df[col_map[col]].astype(float)
            if col in FIELDS or col == "vwap":
                out.loc[df.suspended.eq(True), col] = np.nan
        return out

    # --- Point-in-time Phase-1 extension APIs ---

    def membership_panel(self, universe: str, dates: pd.DatetimeIndex, *, market: str) -> pd.DataFrame:
        """Union of inclusive membership intervals, restricted to the requested sessions."""
        self._check_date_bound(dates[-1].date())
        indices = universe.split("+")
        name = "universe_membership.parquet"
        if not self.has_market_table(name):
            raise DataUnavailable("dynamic universe requires universe_membership.parquet")
        table = self.read_market_table(name, columns=["universe", "symbol", "start_date", "end_date"],
                              filters=[("market", "==", market), ("universe", "in", indices),
                                       ("start_date", "<=", dates[-1].date()),
                                       ("end_date", ">=", dates[0].date())])
        intervals = table.to_pandas()
        symbols = sorted(set(intervals.symbol))
        positions = {symbol: i for i, symbol in enumerate(symbols)}
        mask = np.zeros((len(dates), len(symbols)), dtype=bool)
        for index in indices:
            covered = np.zeros(len(dates), dtype=bool)
            for row in intervals[intervals.universe == index].itertuples():
                first = dates.searchsorted(pd.Timestamp(row.start_date))
                stop = dates.searchsorted(pd.Timestamp(row.end_date), side="right")
                mask[first:stop, positions[row.symbol]] = True
                covered[first:stop] = True
            if not covered.all():
                raise DataUnavailable(f"missing {market}/{index} membership on {dates[~covered][0].date()}")
        frame = pd.DataFrame(mask, index=dates, columns=symbols)
        return frame.loc[:, mask.any(axis=0)].rename_axis(index="date", columns="symbol")

    def universe_members(self, universe: str, as_of_date: date | str) -> pd.DataFrame:
        """Return point-in-time universe constituents (and weights if available) on as_of_date."""
        target = _to_date(as_of_date)
        self._check_date_bound(target)
        name = "universe_membership.parquet"
        if not self.has_market_table(name):
            raise DataUnavailable("snapshot does not contain universe_membership.parquet")
        table = self.read_market_table(
            name,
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

        members["weight"] = np.nan
        return members

    def stock_meta_as_of(self, symbols: list[str] | tuple[str, ...], as_of_date: date | str, *, market: str = "cn") -> pd.DataFrame:
        """Return latest stock metadata (industry, ST, listing info) with effective_date <= as_of_date."""
        target = _to_date(as_of_date)
        self._check_date_bound(target)
        name = "stock_meta_pit.parquet"
        if not self.has_market_table(name):
            raise DataUnavailable("snapshot does not contain stock_meta_pit.parquet")
        table = self.read_market_table(
            name,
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
                table = self.store.read_market_table(
                    "market_daily.parquet",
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
            table = self.store.read_market_table(
                "market_daily.parquet",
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

        raise DataUnavailable(f"unsupported local snapshot interface: {name}")
