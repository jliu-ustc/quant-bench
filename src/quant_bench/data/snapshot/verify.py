"""Cryptographic verification, anti-leakage auditing, and physical cutoff-view materialization."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.data.session import BAOSTOCK_HFQ, SHANGHAI, TENCENT_BARS
from quant_bench.data.snapshot.corpus import CORPUS_DDL, CorpusWriter, RESEARCH_SOURCES
from quant_bench.data.snapshot.schema import (
    FileEntry,
    SnapshotCoverage,
    SnapshotManifest,
    TABLE_SCHEMAS,
    VWAP_FILE,
    VWAP_SCHEMA,
    atomic_write_json,
    atomic_write_parquet,
    compute_snapshot_sha256,
    dt_to_utc_us,
    iso_to_utc_us,
    sha256_file,
)
from quant_bench.data.snapshot.store import LocalSnapshotStore, metadata_through


def _parse_date(value: date | str) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def verify_snapshot(
    snapshot_dir: str | Path,
    *,
    check_reconciliation: bool = True,
) -> dict:
    """Verify cryptographic checksums, schema integrity, financial invariants, and anti-leakage bounds."""
    root = Path(snapshot_dir).resolve()
    store = LocalSnapshotStore(root, verify_hashes=True)
    try:
        manifest = store.manifest
        cutoff = manifest.cutoff_date
        audit: dict[str, object] = {
            "snapshot_id": manifest.snapshot_id,
            "kind": manifest.kind,
            "snapshot_sha256": manifest.snapshot_sha256,
            "cutoff_date": str(cutoff) if cutoff else None,
            "files_verified": len(manifest.files),
            "checks": {},
        }

        # 1. Calendar check
        cal_df = store.read_market_table("calendar.parquet").to_pandas()
        if cal_df.empty:
            raise DataConflict("calendar.parquet is empty")
        for mkt, grp in cal_df.groupby("market", observed=True):
            dates = pd.to_datetime(grp["trade_date"])
            if dates.duplicated().any() or not dates.is_monotonic_increasing:
                raise DataConflict(f"calendar not strictly increasing for market={mkt}")
            if cutoff is not None and dates.max().date() > cutoff:
                raise DataConflict(f"calendar leaks date {dates.max().date()} > cutoff {cutoff}")
        audit["checks"]["calendar"] = {"ok": True, "rows": len(cal_df)}

        # 2. Market daily check
        daily = store.read_market_table("market_daily.parquet").to_pandas()
        if manifest.schema_version == 2 and list(daily) != TABLE_SCHEMAS["market/market_daily.parquet"].names:
            raise DataConflict("expected the 19 price-volume columns in market_daily.parquet")
        if daily.duplicated(subset=["market", "symbol", "date"]).any():
            raise DataConflict("duplicate (market, symbol, date) in market_daily.parquet")
        if not daily.empty and cutoff is not None:
            max_d = pd.to_datetime(daily["date"]).max().date()
            if max_d > cutoff:
                raise DataConflict(f"market_daily leaks date {max_d} > cutoff {cutoff}")

        active = daily.loc[~(daily["suspended"].fillna(False) | daily["source_row_missing"].fillna(False))]
        if not active.empty:
            for col in ("raw_open", "raw_high", "raw_low", "raw_close", "volume"):
                vals = active[col].dropna()
                if not np.isfinite(vals).all():
                    raise DataConflict(f"non-finite values in market_daily.{col}")
            bad_vol = (active["volume"].dropna() < 0).any()
            bad_low = (active["raw_low"].dropna() <= 0).any()
            both_oc = active[["raw_open", "raw_high", "raw_low", "raw_close"]].dropna()
            bad_hl = (
                (both_oc["raw_high"] < both_oc[["raw_open", "raw_close", "raw_low"]].max(axis=1) - 1e-9).any()
                or (both_oc["raw_low"] > both_oc[["raw_open", "raw_close"]].min(axis=1) + 1e-9).any()
            )
            if bad_vol or bad_low or bad_hl:
                raise DataConflict("invalid OHLCV invariants in market_daily.parquet")

            if check_reconciliation:
                sources = manifest.provenance.get("hfq_source_overrides", {})
                direct = [sym for sym, source in sources.items() if source in (BAOSTOCK_HFQ, TENCENT_BARS)]
                quotes = active.loc[active.symbol.isin(direct), ["hfq_open", "hfq_high", "hfq_low", "hfq_close"]]
                if not np.isfinite(quotes).all().all() or (quotes <= 0).any().any():
                    raise DataConflict("incomplete or invalid upstream hfq quotes in market_daily.parquet")
                bao = [sym for sym, source in sources.items() if source == BAOSTOCK_HFQ]
                if not np.isfinite(active.loc[active.symbol.isin(bao), "hfq_factor"]).all():
                    raise DataConflict("missing BaoStock backward adjustment factor")
                hfq_rows = active.dropna(subset=["raw_close", "hfq_close", "hfq_factor"])
                if not hfq_rows.empty:
                    if (hfq_rows["hfq_factor"] <= 0).any():
                        raise DataConflict("non-positive hfq_factor in market_daily.parquet")
                    diff = (hfq_rows["raw_close"] * hfq_rows["hfq_factor"] - hfq_rows["hfq_close"]).abs()
                    max_diff = float(diff.max())
                    if max_diff > 0.00500001:
                        bad_row = hfq_rows.loc[diff.idxmax()]
                        raise DataConflict(
                            f"hfq reconciliation mismatch for {bad_row['symbol']} {bad_row['date']}: diff={max_diff:.6f}"
                        )
        audit["checks"]["market_daily"] = {
            "ok": True,
            "rows": len(daily),
            "symbols": int(daily["symbol"].nunique()) if not daily.empty else 0,
        }

        if store.has_market_table("vwap_supplement.parquet"):
            table = store.read_market_table("vwap_supplement.parquet")
            if not table.schema.equals(VWAP_SCHEMA):
                raise DataConflict("unexpected VWAP supplement schema")
            patch = table.to_pandas()
            keys = ["market", "symbol", "date"]
            if patch.duplicated(keys).any() or patch.isna().any().any():
                raise DataConflict("duplicate or incomplete VWAP supplement row")
            eligible = active.loc[active.amount.isna() & active.volume.gt(0), keys + ["raw_low", "raw_high"]]
            joined = patch.merge(eligible, how="left", on=keys, validate="one_to_one")
            if not (np.isfinite(joined.raw_vwap) & joined.raw_vwap.gt(0)
                    & joined.raw_vwap.between(joined.raw_low, joined.raw_high)).all():
                raise DataConflict("VWAP supplement must match a traded gap and its raw price range")
            audit["checks"]["vwap_supplement"] = {"ok": True, "rows": len(patch)}

        susp_df = store.read_market_table("suspensions.parquet").to_pandas()
        if not susp_df.empty and cutoff is not None:
            if pd.to_datetime(susp_df["start_date"]).max().date() > cutoff:
                raise DataConflict("suspensions leaks start_date beyond cutoff")
            if pd.to_datetime(susp_df["end_date"]).max().date() > cutoff:
                raise DataConflict("suspensions leaks end_date beyond cutoff")
        audit["checks"]["suspensions"] = {"ok": True, "rows": len(susp_df)}

        # 5. Universe membership cutoff check
        if store.has_market_table("universe_membership.parquet"):
            mem_df = store.read_market_table("universe_membership.parquet").to_pandas()
            if not mem_df.empty and cutoff is not None:
                if pd.to_datetime(mem_df["start_date"]).max().date() > cutoff:
                    raise DataConflict("universe_membership leaks start_date beyond cutoff")
                if pd.to_datetime(mem_df["end_date"]).max().date() > cutoff:
                    raise DataConflict("universe_membership leaks end_date beyond cutoff")
            audit["checks"]["universe_membership"] = {"ok": True, "rows": len(mem_df)}

        # 6. Research corpus SQLite check
        for rel in manifest.files:
            if not (rel.startswith("research/") and rel.endswith(".sqlite")) or rel == "research/financials.sqlite":
                continue
            db_path = root / rel
            conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
            try:
                doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                fts_count = int(conn.execute("SELECT COUNT(*) FROM documents_fts").fetchone()[0])
                if doc_count != fts_count:
                    raise DataConflict(f"research_corpus FTS5 out of sync: docs={doc_count} vs fts={fts_count}")
                bad_ts = conn.execute("SELECT doc_id, available_at, available_at_us FROM documents").fetchall()
                cutoff_us = (
                    dt_to_utc_us(datetime.combine(cutoff, dt_time.max, ZoneInfo("America/New_York") if manifest.coverage.markets == ["us"] else SHANGHAI))
                    if cutoff is not None
                    else None
                )
                for doc_id, avail_iso, avail_us in bad_ts:
                    expected_us = iso_to_utc_us(avail_iso)
                    if expected_us != avail_us:
                        raise DataConflict(f"research_corpus timestamp mismatch for {doc_id}")
                    if cutoff_us is not None and avail_us > cutoff_us:
                        raise DataConflict(f"research_corpus leaks document {doc_id} beyond cutoff {cutoff}")
                audit["checks"][db_path.stem] = {"ok": True, "documents": doc_count}
            finally:
                conn.close()

        return audit
    finally:
        store.close()


def _truncate_sqlite_corpus(src_db: Path, dst_db: Path, cutoff_date: date, zone=SHANGHAI) -> tuple[FileEntry, list[str], int]:
    cutoff_us = dt_to_utc_us(datetime.combine(cutoff_date, dt_time.max, zone))
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qb-corpus-trunc-") as tmp_str:
        work_dst = Path(tmp_str) / "corpus.sqlite"
        dst = sqlite3.connect(str(work_dst))
        src = sqlite3.connect(f"file:{src_db}?mode=ro&immutable=1", uri=True)
        try:
            dst.execute("PRAGMA journal_mode = MEMORY;")
            dst.execute("PRAGMA synchronous = OFF;")
            dst.execute("PRAGMA foreign_keys = ON;")
            dst.executescript(CORPUS_DDL)

            rows = src.execute(
                """
                SELECT doc_id, source, symbol, broadcast_date, title, abstract,
                       authors_json, version, url, evidence, mime, truncated,
                       available_at, available_at_us, sha256, search_tokens
                FROM documents
                WHERE available_at_us <= ?
                ORDER BY rowid
                """,
                (cutoff_us,),
            ).fetchall()
            dst.executemany(
                """
                INSERT INTO documents (
                    doc_id, source, symbol, broadcast_date, title, abstract,
                    authors_json, version, url, evidence, mime, truncated,
                    available_at, available_at_us, sha256, search_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            ft_rows = src.execute(
                """
                SELECT f.doc_id, f.fulltext_zlib, f.fulltext_sha256, f.char_length
                FROM document_fulltext f
                JOIN documents d ON d.doc_id = f.doc_id
                WHERE d.available_at_us <= ?
                """,
                (cutoff_us,),
            ).fetchall()
            dst.executemany(
                "INSERT INTO document_fulltext (doc_id, fulltext_zlib, fulltext_sha256, char_length) VALUES (?, ?, ?, ?)",
                ft_rows,
            )
            dst.execute("INSERT INTO documents_fts(documents_fts) VALUES('rebuild');")
            dst.commit()
            dst.execute("ANALYZE;")
            dst.execute("PRAGMA journal_mode = DELETE;")
            dst.execute("VACUUM;")
            sources = [r[0] for r in dst.execute("SELECT DISTINCT source FROM documents ORDER BY source").fetchall()]
            doc_count = int(dst.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            dst.commit()
        finally:
            src.close()
            dst.close()
        tmp_dst = dst_db.with_suffix(".sqlite.tmp")
        shutil.copyfile(work_dst, tmp_dst)
        os.replace(tmp_dst, dst_db)
    entry = FileEntry(sha256=sha256_file(dst_db), bytes=dst_db.stat().st_size, rows=doc_count)
    return entry, sources, doc_count

def materialize_cutoff_view(
    snapshot_dir: str | Path,
    output_dir: str | Path,
    cutoff_date: date | str,
    *,
    overwrite: bool = False,
) -> dict:
    """Create a physically truncated read-only view containing zero data past cutoff_date."""
    src_root = Path(snapshot_dir).resolve()
    dst_root = Path(output_dir).resolve()
    cutoff = _parse_date(cutoff_date)

    if dst_root.exists():
        if not overwrite:
            raise FileExistsError(f"target cutoff view already exists: {dst_root}")
        shutil.rmtree(dst_root)

    store = LocalSnapshotStore(src_root, verify_hashes=True)
    parent = store.manifest
    store.close()

    if cutoff < parent.coverage.first_date:
        raise ValueError(f"cutoff {cutoff} precedes snapshot first_date {parent.coverage.first_date}")

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst_root.parent, prefix=".view-stage-") as stage_str:
        stage = Path(stage_str) / "view"
        stage.mkdir(parents=True)
        files: dict[str, FileEntry] = {}

        hfq_sources = {}
        # Truncate each Parquet table physically (including clamping interval end_dates to cutoff!)
        schemas = dict(TABLE_SCHEMAS)
        if store.has_market_table("vwap_supplement.parquet"):
            schemas[VWAP_FILE] = VWAP_SCHEMA
        for rel, schema in schemas.items():
            name = Path(rel).name
            if not store.has_market_table(name):
                continue
            df = store.read_market_table(name).to_pandas()
            if rel == "market/calendar.parquet":
                df = df.loc[pd.to_datetime(df["trade_date"]).dt.date <= cutoff]
            elif rel == VWAP_FILE:
                df = df.loc[pd.to_datetime(df["date"]).dt.date <= cutoff]
            elif rel == "market/market_daily.parquet":
                df = df.loc[pd.to_datetime(df["date"]).dt.date <= cutoff]
                visible = set(df.loc[df["raw_close"].notna(), "symbol"])
                hfq_sources = {s: v for s, v in parent.provenance.get("hfq_source_overrides", {}).items() if s in visible}
            elif rel == "market/suspensions.parquet":
                df = df.loc[pd.to_datetime(df["start_date"]).dt.date <= cutoff].copy()
                if not df.empty:
                    df["end_date"] = pd.to_datetime(df["end_date"]).dt.date.map(lambda d: min(d, cutoff))
            elif rel == "market/universe_membership.parquet":
                df = df.loc[pd.to_datetime(df["start_date"]).dt.date <= cutoff].copy()
                if not df.empty:
                    df["end_date"] = pd.to_datetime(df["end_date"]).dt.date.map(lambda d: min(d, cutoff))
            elif rel == "market/stock_meta_pit.parquet":
                df = metadata_through(df.loc[pd.to_datetime(df["effective_date"]).dt.date <= cutoff].copy(), cutoff)
            for field in schema:
                if field.nullable and field.name not in df:
                    df[field.name] = None
            table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
            files[rel] = atomic_write_parquet(stage / rel, table)

        # Truncate research SQLite corpus physically
        research_sources: list[str] = []
        research_docs = 0
        for rel in parent.files:
            if not rel.startswith("research/") or not rel.endswith(".sqlite"):
                continue
            if rel == "research/financials.sqlite":
                from .financials import copy_window
                symbols = pq.read_table(stage / "market/market_daily.parquet", columns=["symbol"])["symbol"].unique().to_pylist()
                rows = copy_window(src_root / rel, stage / rel, parent.coverage.markets[0],
                                   date.min, cutoff, symbols)
                files[rel] = FileEntry(sha256=sha256_file(stage / rel), bytes=(stage / rel).stat().st_size, rows=rows)
            else:
                zone = ZoneInfo("America/New_York") if parent.coverage.markets == ["us"] else SHANGHAI
                kind = Path(rel).stem
                if kind in RESEARCH_SOURCES:
                    end_us = dt_to_utc_us(datetime.combine(cutoff, dt_time.max, zone))
                    with CorpusWriter(stage / rel) as writer:
                        writer.copy_sources(src_root / rel, RESEARCH_SOURCES[kind], bounds=(-2**63, end_us))
                        counts = writer.finalize()
                    sources, count = list(counts), sum(counts.values())
                    entry = FileEntry(sha256=sha256_file(stage / rel), bytes=(stage / rel).stat().st_size, rows=count)
                else:
                    entry, sources, count = _truncate_sqlite_corpus(src_root / rel, stage / rel, cutoff, zone)
                files[rel] = entry
                research_sources.extend(sources)
                research_docs += count

        cal_df = pq.read_table(stage / "market" / "calendar.parquet").to_pandas()
        daily_df = pq.read_table(stage / "market" / "market_daily.parquet", columns=["symbol"]).to_pandas()
        last_d = pd.to_datetime(cal_df["trade_date"]).max().date() if not cal_df.empty else cutoff
        first_d = pd.to_datetime(cal_df["trade_date"]).min().date() if not cal_df.empty else parent.coverage.first_date

        coverage = SnapshotCoverage(
            markets=list(parent.coverage.markets),
            universes=list(parent.coverage.universes),
            symbols_count=int(daily_df["symbol"].nunique()) if not daily_df.empty else 0,
            first_date=first_d,
            last_date=min(last_d, cutoff),
            membership_mode=parent.coverage.membership_mode,
            weight_mode=parent.coverage.weight_mode,
            research_sources=research_sources,
            research_docs_count=research_docs,
            has_qlib_binary=False,
        )
        view_manifest = SnapshotManifest(
            schema_version=parent.schema_version,
            kind="cutoff_view",
            snapshot_id=f"{parent.snapshot_id}@cutoff-{cutoff.isoformat()}",
            built_at_utc=datetime.now(timezone.utc).isoformat(),
            source_versions=dict(parent.source_versions),
            provenance={"materialized_from": parent.snapshot_id, "cutoff_date": cutoff.isoformat(),
                        "hfq_source_overrides": hfq_sources},
            coverage=coverage,
            cutoff_date=cutoff,
            parent_snapshot_sha256=parent.snapshot_sha256,
            files=files,
            snapshot_sha256=compute_snapshot_sha256(files),
        )
        atomic_write_json(stage / "view_manifest.json", view_manifest.model_dump(mode="json"))
        stage.rename(dst_root)

    return verify_snapshot(dst_root)


def vwap_gaps(snapshot, reasons, start, end):
    market = snapshot / "market"
    columns = ["symbol", "date", "raw_open", "raw_high", "raw_low", "raw_close", "volume", "amount"]
    bars = pd.read_parquet(market / "market_daily.parquet", columns=columns)
    bars["date"] = pd.to_datetime(bars.date)
    bars = bars[bars.date.between(start, end) & bars.volume.gt(0)]
    membership = pd.read_parquet(market / "universe_membership.parquet")
    daily = bars.merge(membership[["symbol", "start_date", "end_date"]], on="symbol")
    daily = daily[daily.date.between(pd.to_datetime(daily.start_date), pd.to_datetime(daily.end_date))]
    keys = ["symbol", "date"]
    if daily.duplicated(keys).any():
        raise ValueError("ambiguous membership intervals")
    missing = daily.loc[daily.amount.isna(), columns[:-1]].copy()
    report = pd.read_csv(reasons, parse_dates=["date"], usecols=keys + ["reason"])
    missing = missing.merge(report, on=keys, how="left", validate="one_to_one")
    if missing.reason.isna().any():
        raise ValueError("missing reason report is inconsistent with the snapshot")
    return len(daily), missing.sort_values(keys)


def compare_raw_vwap(missing, vendor):
    """Keep disagreement visible. Never mix a foreign volume with the snapshot's amount."""
    fields = ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount", "vwap"]
    other = vendor[fields].rename(columns={"ts_code":"symbol", "trade_date":"date"}).copy()
    other["date"] = pd.to_datetime(other.date.astype(str), format="%Y%m%d")
    for key in fields[2:]:
        other[key] = pd.to_numeric(other[key], errors="coerce")
    out = missing.merge(other, on=["symbol","date"], how="left", validate="one_to_one", indicator=True)
    positive = (np.isfinite(out[fields[2:]]) & out[fields[2:]].gt(0)).all(axis=1)
    prices = np.logical_and.reduce([np.isclose(out[f"raw_{k}"], out[k], rtol=0, atol=.005)
                                    for k in ("open", "high", "low", "close")])
    implied = out.amount / out.vol.where(out.vol.gt(0))
    out["check"] = np.select(
        [out._merge.eq("left_only"), ~positive, ~prices, out.volume.ne(out.vol),
         ~np.isclose(implied, out.vwap, atol=.0051, rtol=0),
         ~implied.between(out.raw_low, out.raw_high)],
        ["missing", "invalid_vendor_bar", "price_mismatch", "volume_mismatch",
         "vwap_mismatch", "review_trade_scope"], default="matched_for_review")
    return out.drop(columns="_merge")


def snapshot_info(snapshot_dir: str | Path) -> dict:
    root = Path(snapshot_dir).resolve()
    store = LocalSnapshotStore(root, verify_hashes=False)
    try:
        m = store.manifest
        total_bytes = sum(e.bytes for e in m.files.values())
        return {
            "path": str(root),
            "kind": m.kind,
            "snapshot_id": m.snapshot_id,
            "snapshot_sha256": m.snapshot_sha256,
            "parent_snapshot_sha256": m.parent_snapshot_sha256,
            "built_at_utc": m.built_at_utc,
            "cutoff_date": str(m.cutoff_date) if m.cutoff_date else None,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "file_count": len(m.files),
            "coverage": m.coverage.model_dump(mode="json"),
            "provenance": m.provenance,
        }
    finally:
        store.close()
