"""Cryptographic verification, anti-leakage auditing, and physical cutoff-view materialization."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.data.policy import BAOSTOCK_HFQ, SHANGHAI, TENCENT_BARS
from quant_bench.data.snapshot.corpus import CORPUS_DDL
from quant_bench.data.snapshot.schema import (
    FileEntry,
    SnapshotCoverage,
    SnapshotManifest,
    TABLE_SCHEMAS,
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
    check_qlib: bool = False,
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
        cal_df = pq.read_table(root / "market" / "calendar.parquet").to_pandas()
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
        daily = pq.read_table(root / "market" / "market_daily.parquet").to_pandas()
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

        # 3. Corporate actions & suspensions cutoff checks
        if (root / "market" / "corporate_actions.parquet").is_file():
            ca_df = pq.read_table(root / "market" / "corporate_actions.parquet").to_pandas()
            if not ca_df.empty and cutoff is not None:
                if pd.to_datetime(ca_df["ex_date"]).max().date() > cutoff:
                    raise DataConflict("corporate_actions leaks ex_date beyond cutoff")
            audit["checks"]["corporate_actions"] = {"ok": True, "rows": len(ca_df)}

        susp_df = pq.read_table(root / "market" / "suspensions.parquet").to_pandas()
        if not susp_df.empty and cutoff is not None:
            if pd.to_datetime(susp_df["start_date"]).max().date() > cutoff:
                raise DataConflict("suspensions leaks start_date beyond cutoff")
            if pd.to_datetime(susp_df["end_date"]).max().date() > cutoff:
                raise DataConflict("suspensions leaks end_date beyond cutoff")
        audit["checks"]["suspensions"] = {"ok": True, "rows": len(susp_df)}

        # 4. Fundamentals PIT anti-lookahead check
        fund_path = root / "market" / "fundamentals_pit.parquet"
        if fund_path.is_file():
            fund_df = pq.read_table(fund_path).to_pandas()
            if not fund_df.empty:
                for ts in fund_df["available_at"]:
                    iso_to_utc_us(str(ts))
                both = fund_df.dropna(subset=["report_date", "effective_date"])
                if not both.empty and (pd.to_datetime(both["effective_date"]) < pd.to_datetime(both["report_date"])).any():
                    raise DataConflict("fundamentals_pit has effective_date earlier than report_date")
                if cutoff is not None and pd.to_datetime(fund_df["effective_date"]).max().date() > cutoff:
                    raise DataConflict("fundamentals_pit leaks effective_date beyond cutoff")
            audit["checks"]["fundamentals_pit"] = {"ok": True, "rows": len(fund_df)}

        # 5. Universe membership cutoff check
        mem_path = root / "market" / "universe_membership.parquet"
        if mem_path.is_file():
            mem_df = pq.read_table(mem_path).to_pandas()
            if not mem_df.empty and cutoff is not None:
                if pd.to_datetime(mem_df["start_date"]).max().date() > cutoff:
                    raise DataConflict("universe_membership leaks start_date beyond cutoff")
                if pd.to_datetime(mem_df["end_date"]).max().date() > cutoff:
                    raise DataConflict("universe_membership leaks end_date beyond cutoff")
            audit["checks"]["universe_membership"] = {"ok": True, "rows": len(mem_df)}

        # 6. Research corpus SQLite check
        db_path = root / "research" / "research_corpus.sqlite"
        if db_path.is_file():
            conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
            try:
                doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                fts_count = int(conn.execute("SELECT COUNT(*) FROM documents_fts").fetchone()[0])
                if doc_count != fts_count:
                    raise DataConflict(f"research_corpus FTS5 out of sync: docs={doc_count} vs fts={fts_count}")
                bad_ts = conn.execute("SELECT doc_id, available_at, available_at_us FROM documents").fetchall()
                cutoff_us = (
                    dt_to_utc_us(datetime.combine(cutoff, dt_time.max, SHANGHAI))
                    if cutoff is not None
                    else None
                )
                for doc_id, avail_iso, avail_us in bad_ts:
                    expected_us = iso_to_utc_us(avail_iso)
                    if expected_us != avail_us:
                        raise DataConflict(f"research_corpus timestamp mismatch for {doc_id}")
                    if cutoff_us is not None and avail_us > cutoff_us:
                        raise DataConflict(f"research_corpus leaks document {doc_id} beyond cutoff {cutoff}")
                audit["checks"]["research_corpus"] = {"ok": True, "documents": doc_count}
            finally:
                conn.close()

        # 7. Optional Qlib binary parity check (replicates AlphaBench verify_provider)
        if check_qlib and manifest.coverage.has_qlib_binary:
            from quant_bench.data.builder.qlib_export import verify_qlib_binary

            qlib_checks = {}
            for mkt in manifest.coverage.markets:
                qdir = root / "qlib" / mkt
                if qdir.is_dir():
                    qlib_checks[mkt] = verify_qlib_binary(root, qdir, market=mkt)
            audit["checks"]["qlib_binary"] = qlib_checks

        return audit
    finally:
        store.close()


def _truncate_sqlite_corpus(src_db: Path, dst_db: Path, cutoff_date: date) -> tuple[FileEntry, list[str], int]:
    cutoff_us = dt_to_utc_us(datetime.combine(cutoff_date, dt_time.max, SHANGHAI))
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
    build_qlib: bool = False,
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
        for rel, schema in TABLE_SCHEMAS.items():
            src_file = src_root / rel
            if not src_file.is_file():
                continue
            df = pq.read_table(src_file).to_pandas()
            if rel == "market/calendar.parquet":
                df = df.loc[pd.to_datetime(df["trade_date"]).dt.date <= cutoff]
            elif rel == "market/market_daily.parquet":
                df = df.loc[pd.to_datetime(df["date"]).dt.date <= cutoff]
                visible = set(df.loc[df["raw_close"].notna(), "symbol"])
                hfq_sources = {s: v for s, v in parent.provenance.get("hfq_source_overrides", {}).items() if s in visible}
            elif rel == "market/corporate_actions.parquet":
                df = df.loc[pd.to_datetime(df["ex_date"]).dt.date <= cutoff].copy()
            elif rel == "market/suspensions.parquet":
                df = df.loc[pd.to_datetime(df["start_date"]).dt.date <= cutoff].copy()
                if not df.empty:
                    df["end_date"] = pd.to_datetime(df["end_date"]).dt.date.map(lambda d: min(d, cutoff))
            elif rel == "market/universe_membership.parquet":
                df = df.loc[pd.to_datetime(df["start_date"]).dt.date <= cutoff].copy()
                if not df.empty:
                    df["end_date"] = pd.to_datetime(df["end_date"]).dt.date.map(lambda d: min(d, cutoff))
            elif rel == "market/universe_weights.parquet":
                df = df.loc[pd.to_datetime(df["date"]).dt.date <= cutoff]
            elif rel in ("market/stock_meta_pit.parquet", "market/fundamentals_pit.parquet"):
                df = df.loc[pd.to_datetime(df["effective_date"]).dt.date <= cutoff].copy()
                if rel == "market/stock_meta_pit.parquet":
                    df = metadata_through(df, cutoff)
            if parent.schema_version == 1:
                # Preserve historical snapshots and their legacy fields in cutoff views.
                schema = pq.read_schema(src_file).remove_metadata()
            for field in schema:
                if field.nullable and field.name not in df:
                    df[field.name] = None
            table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
            files[rel] = atomic_write_parquet(stage / rel, table)

        # Truncate research SQLite corpus physically
        research_sources: list[str] = []
        research_docs = 0
        src_db = src_root / "research" / "research_corpus.sqlite"
        if src_db.is_file():
            entry, research_sources, research_docs = _truncate_sqlite_corpus(
                src_db, stage / "research" / "research_corpus.sqlite", cutoff
            )
            files["research/research_corpus.sqlite"] = entry

        # Optional Qlib binary view compilation
        has_qlib = False
        if build_qlib:
            from quant_bench.data.builder.qlib_export import export_qlib_binary

            for mkt in parent.coverage.markets:
                q_entries = export_qlib_binary(stage, stage / "qlib" / mkt, market=mkt, cutoff_date=cutoff)
                for q_rel, q_entry in q_entries.items():
                    files[q_rel] = q_entry
                has_qlib = True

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
            has_qlib_binary=has_qlib,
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

    return verify_snapshot(dst_root, check_qlib=build_qlib)
