"""Canonical schemas, manifest contracts, atomic I/O, and bilingual FTS tokenization for frozen snapshots."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from quant_bench.report import fingerprint

SNAPSHOT_SCHEMA_VERSION = 2

CALENDAR_SCHEMA = pa.schema([
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("trade_date", pa.date32(), nullable=False),
])

MARKET_DAILY_SCHEMA = pa.schema([
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("date", pa.date32(), nullable=False),
    # Unadjusted execution quotes
    pa.field("raw_open", pa.float64(), nullable=True),
    pa.field("raw_high", pa.float64(), nullable=True),
    pa.field("raw_low", pa.float64(), nullable=True),
    pa.field("raw_close", pa.float64(), nullable=True),
    pa.field("volume", pa.float64(), nullable=True),
    pa.field("amount", pa.float64(), nullable=True),
    # Backward-adjusted research quotes (never forward-adjusted / qfq)
    pa.field("hfq_open", pa.float64(), nullable=True),
    pa.field("hfq_high", pa.float64(), nullable=True),
    pa.field("hfq_low", pa.float64(), nullable=True),
    pa.field("hfq_close", pa.float64(), nullable=True),
    pa.field("hfq_factor", pa.float64(), nullable=True),
    # Execution controls
    pa.field("limit_up", pa.float64(), nullable=True),
    pa.field("limit_down", pa.float64(), nullable=True),
    pa.field("no_price_limit", pa.bool_(), nullable=False),
    pa.field("suspended", pa.bool_(), nullable=False),
    pa.field("source_row_missing", pa.bool_(), nullable=False),
])

CORPORATE_ACTIONS_SCHEMA = pa.schema([
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("ex_date", pa.date32(), nullable=False),
    pa.field("record_date", pa.date32(), nullable=False),
    pa.field("pay_date", pa.date32()),
    pa.field("share_credit_date", pa.date32()),
    pa.field("listing_date", pa.date32()),
    pa.field("listing_source", pa.string()),
    pa.field("ann_date", pa.date32(), nullable=True),
    pa.field("report_period", pa.string(), nullable=True),
    pa.field("dividend_type", pa.string(), nullable=True),
    # Stored as decimal strings to avoid float rounding drift during Decimal reconciliation
    pa.field("cash_per_share", pa.string(), nullable=False),
    pa.field("shares_per_share", pa.string(), nullable=False),
    pa.field("bonus_per_10", pa.string(), nullable=True),
    pa.field("transfer_per_10", pa.string(), nullable=True),
    pa.field("cash_per_10", pa.string(), nullable=True),
    pa.field("holder_shares_per_share", pa.string(), nullable=True),
    pa.field("is_restructuring", pa.bool_(), nullable=True),
    pa.field("allocation_basis", pa.string(), nullable=True),
])

SUSPENSIONS_SCHEMA = pa.schema([
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("start_date", pa.date32(), nullable=False),
    pa.field("end_date", pa.date32(), nullable=False),
    pa.field("term", pa.string(), nullable=False),
    pa.field("reason", pa.string(), nullable=True),
    pa.field("source", pa.string(), nullable=True),
])

UNIVERSE_MEMBERSHIP_SCHEMA = pa.schema([
    pa.field("universe", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("start_date", pa.date32(), nullable=False),
    pa.field("end_date", pa.date32(), nullable=False),
])

UNIVERSE_WEIGHTS_SCHEMA = pa.schema([
    pa.field("universe", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("date", pa.date32(), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("weight", pa.float64(), nullable=False),
])

STOCK_META_PIT_SCHEMA = pa.schema([
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("available_at", pa.string(), nullable=False),
    pa.field("effective_date", pa.date32(), nullable=False),
    pa.field("exchange", pa.string(), nullable=True),
    pa.field("list_date", pa.date32(), nullable=True),
    pa.field("delist_date", pa.date32(), nullable=True),
    pa.field("is_st", pa.bool_(), nullable=False),
])

FUNDAMENTALS_PIT_SCHEMA = pa.schema([
    pa.field("market", pa.dictionary(pa.int16(), pa.string()), nullable=False),
    pa.field("symbol", pa.dictionary(pa.int32(), pa.string()), nullable=False),
    pa.field("available_at", pa.string(), nullable=False),
    pa.field("effective_date", pa.date32(), nullable=False),
    pa.field("report_date", pa.date32(), nullable=True),
    pa.field("report_pub_date", pa.date32(), nullable=True),
    pa.field("total_shares", pa.int64(), nullable=True),
    pa.field("total_mv", pa.float64(), nullable=True),
    pa.field("circ_mv", pa.float64(), nullable=True),
    pa.field("pe_ttm", pa.float64(), nullable=True),
    pa.field("pb", pa.float64(), nullable=True),
    pa.field("ps_ttm", pa.float64(), nullable=True),
    pa.field("roe", pa.float64(), nullable=True),
    pa.field("roe_ttm_proxy", pa.float64(), nullable=True),
])

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "market/calendar.parquet": CALENDAR_SCHEMA,
    "market/market_daily.parquet": MARKET_DAILY_SCHEMA,
    "market/corporate_actions.parquet": CORPORATE_ACTIONS_SCHEMA,
    "market/suspensions.parquet": SUSPENSIONS_SCHEMA,
    "market/universe_membership.parquet": UNIVERSE_MEMBERSHIP_SCHEMA,
    "market/universe_weights.parquet": UNIVERSE_WEIGHTS_SCHEMA,
    "market/stock_meta_pit.parquet": STOCK_META_PIT_SCHEMA,
    "market/fundamentals_pit.parquet": FUNDAMENTALS_PIT_SCHEMA,
}

REQUIRED_MARKET_FILES = (
    "market/calendar.parquet",
    "market/market_daily.parquet",
    "market/suspensions.parquet",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class FileEntry(StrictModel):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)
    rows: int | None = Field(default=None, ge=0)


class SnapshotCoverage(StrictModel):
    markets: list[str]
    universes: list[str] = Field(default_factory=list)
    symbols_count: int = Field(ge=0)
    first_date: date
    last_date: date
    membership_mode: Literal[
        "point_in_time_baostock_exact",
        "point_in_time_qlib_community",
        "point_in_time_custom",
        "explicit_universe",
        "static_fallback",
    ] = "explicit_universe"
    weight_mode: Literal[
        "official_daily",
        "float_cap_reconstructed",
        "equal_weight",
        "none",
    ] = "none"
    research_sources: list[str] = Field(default_factory=list)
    research_docs_count: int = Field(default=0, ge=0)
    has_qlib_binary: bool = False


class SnapshotManifest(StrictModel):
    schema_version: Literal[1, 2] = SNAPSHOT_SCHEMA_VERSION
    kind: Literal["snapshot", "cutoff_view"] = "snapshot"
    snapshot_id: str = Field(min_length=1, max_length=128)
    built_at_utc: str
    builder_version: str = "2.0.0"
    source_versions: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, object] = Field(default_factory=dict)
    coverage: SnapshotCoverage
    cutoff_date: date | None = None
    parent_snapshot_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    files: dict[str, FileEntry]
    snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_snapshot_sha256(files: dict[str, FileEntry | dict]) -> str:
    normalized = {
        rel: (entry.model_dump(mode="json") if isinstance(entry, FileEntry) else entry)
        for rel, entry in sorted(files.items())
    }
    return fingerprint(normalized)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_bytes(
        path,
        (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def atomic_write_parquet(
    path: Path,
    table: pa.Table,
    *,
    row_group_size: int = 65536,
    compression: str = "zstd",
    compression_level: int = 3,
) -> FileEntry:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet.tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        pq.write_table(
            table,
            temp,
            compression=compression,
            compression_level=compression_level,
            row_group_size=row_group_size,
            write_statistics=True,
            use_dictionary=True,
        )
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return FileEntry(sha256=sha256_file(path), bytes=path.stat().st_size, rows=table.num_rows)


def dt_to_utc_us(stamp: datetime) -> int:
    if stamp.tzinfo is None:
        raise ValueError("available_at timestamp must include a timezone")
    utc = stamp.astimezone(timezone.utc)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delta = utc - epoch
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def iso_to_utc_us(value: str) -> int:
    return dt_to_utc_us(datetime.fromisoformat(value))


_TOKEN_CHUNK = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_.-]+")


def tokenize_bilingual(text: str) -> str:
    """Produce deterministic whitespace tokens for SQLite FTS5 unicode61 covering both ASCII words and CJK 1/2-grams."""
    if not text:
        return ""
    tokens: list[str] = []
    for chunk in _TOKEN_CHUNK.findall(text):
        first = chunk[0]
        if "\u4e00" <= first <= "\u9fff":
            chars = list(chunk)
            tokens.extend(chars)
            if len(chars) > 1:
                tokens.extend(chunk[i : i + 2] for i in range(len(chars) - 1))
        else:
            tokens.append(chunk.lower())
    return " ".join(tokens)


def normalize_symbol(symbol: str, market: str = "cn") -> str:
    raw = str(symbol).strip()
    if market == "cn":
        low = raw.lower()
        if re.fullmatch(r"(sh|sz|bj)[0-9]{6}", low):
            return low
        digits = re.sub(r"[^0-9]", "", raw)
        if len(digits) == 6:
            if digits.startswith(("6", "9")):
                return "sh" + digits
            if digits.startswith(("0", "2", "3")):
                return "sz" + digits
            if digits.startswith(("4", "8")):
                return "bj" + digits
    return raw.upper() if market == "us" else raw.lower()
