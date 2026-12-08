"""End-to-end offline snapshot build, incremental update, and inspection orchestration."""
from __future__ import annotations

import importlib.metadata
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict
from quant_bench.data.builder.corpus import build_research_corpus
from quant_bench.data.builder.market import DirectAKShareProvider, _RawStageCache, build_market_tables
from quant_bench.data.builder.qlib_export import export_qlib_binary
from quant_bench.data.builder.universe import (
    UniverseResolution,
    load_baostock_exact_instruments,
    load_explicit_universe,
    load_qlib_community_instruments,
    load_universe_from_file,
)
from quant_bench.data.policy import CALENDAR
from quant_bench.data.snapshot.schema import (
    FileEntry,
    SnapshotCoverage,
    SnapshotManifest,
    atomic_write_json,
    compute_snapshot_sha256,
    sha256_file,
)
from quant_bench.data.snapshot.store import LocalSnapshotStore
from quant_bench.data.snapshot.verify import verify_snapshot


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def resolve_universe_spec(
    universe_spec: str,
    *,
    start_date: date,
    end_date: date,
    cache_dir: Path,
    qlib_tag: str | None = None,
    market: str = "cn",
    use_baostock: bool = False,
    trade_dates: list[date] | None = None,
    bs_client=None,
    progress_cb=None,
) -> UniverseResolution:
    spec = universe_spec.strip()
    path = Path(spec)
    if path.is_file():
        return load_universe_from_file(path, start_date, end_date, market=market)

    tokens = [t.strip().lower() for t in spec.replace(",", "+").split("+") if t.strip()]
    bs_supported = {"csi300", "csi500"}
    if use_baostock and market == "cn" and trade_dates and tokens and all(t in bs_supported for t in tokens):
        return load_baostock_exact_instruments(
            tokens,
            start_date,
            end_date,
            trade_dates,
            cache_dir,
            bs_client=bs_client,
            market=market,
            progress_cb=progress_cb,
        )

    known_qlib = {"csi300", "csi500", "csi1000", "csi800", "all"}
    if tokens and all(t in known_qlib for t in tokens):
        res = load_qlib_community_instruments(tokens, cache_dir, tag=qlib_tag, market=market)
        mem = res.membership
        active = mem.loc[(mem["end_date"] >= start_date) & (mem["start_date"] <= end_date)].copy()
        res.membership = active
        res.symbols = sorted(active["symbol"].unique().tolist())
        return res

    # Treat as comma-separated explicit symbol list
    return load_explicit_universe(tokens, start_date, end_date, universe_name="custom", market=market)


def build_snapshot(
    *,
    output_dir: str | Path,
    universe_spec: str,
    start_date: date | str,
    end_date: date | str,
    snapshot_id: str | None = None,
    market: str = "cn",
    provider=None,
    workers: int = 4,
    resume: bool = True,
    overwrite: bool = False,
    on_reconcile_error: str = "raise",
    derive_price_limits: bool = True,
    fetch_suspensions: bool = True,
    use_baostock: bool | None = None,
    bs_client=None,
    enforce_price_limit_invariant: bool = True,
    with_qlib: bool = False,
    with_corpus: bool = False,
    reuse_corpus_from: str | Path | None = None,
    corpus_sources: list[str] | None = None,
    corpus_seeds_path: Path | None = None,
    corpus_max_symbols: int | None = None,
    corpus_cctv_days: int = 30,
    corpus_fetch_pdfs: bool = False,
    qlib_tag: str | None = None,
    staging_dir: str | Path | None = None,
    parent_snapshot_sha256: str | None = None,
    progress_cb=None,
) -> dict:
    """Build a versioned, checksum-verified offline frozen snapshot atomically."""
    out_root = Path(output_dir).resolve()
    start_d = start_date if isinstance(start_date, date) else date.fromisoformat(str(start_date))
    end_d = end_date if isinstance(end_date, date) else date.fromisoformat(str(end_date))
    if start_d >= end_d:
        raise ValueError(f"start_date ({start_d}) must precede end_date ({end_d})")

    if out_root.exists():
        if not overwrite:
            raise FileExistsError(f"snapshot output directory already exists: {out_root}")
        shutil.rmtree(out_root)

    out_root.parent.mkdir(parents=True, exist_ok=True)
    snap_id = snapshot_id or out_root.name
    import uuid
    cache_root = Path(staging_dir).resolve() if staging_dir else (out_root.parent / f".staging-{snap_id}")
    cache_root.mkdir(parents=True, exist_ok=True)
    if not resume and (cache_root / "raw_cache").exists():
        shutil.rmtree(cache_root / "raw_cache")
    (cache_root / "raw_cache").mkdir(parents=True, exist_ok=True)
    stage_root = cache_root / f"run-{uuid.uuid4().hex[:10]}"
    stage_root.mkdir(parents=True, exist_ok=True)
    # Symlink shared raw_cache into isolated per-run stage directory
    (stage_root / "raw_cache").symlink_to((cache_root / "raw_cache").resolve(), target_is_directory=True)

    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    active_provider = provider or DirectAKShareProvider()
    enable_baostock = (
        use_baostock
        if use_baostock is not None
        else (market == "cn" and (bs_client is not None or isinstance(active_provider, DirectAKShareProvider)))
    )

    trade_dates_for_uni: list[date] | None = None
    tokens = [t.strip().lower() for t in universe_spec.strip().replace(",", "+").split("+") if t.strip()]
    if enable_baostock and market == "cn" and not Path(universe_spec.strip()).is_file() and tokens and all(t in {"csi300", "csi500"} for t in tokens):
        cal_cache = _RawStageCache(stage_root / "raw_cache", enabled=resume)
        cal_rows = cal_cache.get_or_fetch(f"calendar_{market}", lambda: active_provider.fetch(CALENDAR, {}))
        all_days = pd.DatetimeIndex(pd.to_datetime([r["trade_date"] for r in cal_rows])).normalize().sort_values().unique()
        in_win = all_days[(all_days >= pd.Timestamp(start_d)) & (all_days <= pd.Timestamp(end_d))]
        trade_dates_for_uni = [ts.date() for ts in in_win]

    notify(f"Resolving universe '{universe_spec}' for {start_d}..{end_d}...")
    uni_res = resolve_universe_spec(
        universe_spec,
        start_date=start_d,
        end_date=end_d,
        cache_dir=stage_root / "raw_cache",
        qlib_tag=qlib_tag,
        market=market,
        use_baostock=enable_baostock,
        trade_dates=trade_dates_for_uni,
        bs_client=bs_client,
        progress_cb=progress_cb,
    )
    notify(f"Resolved {len(uni_res.symbols)} symbols (mode={uni_res.membership_mode})")

    mkt_result = build_market_tables(
        provider=active_provider,
        symbols=uni_res.symbols,
        start_date=start_d,
        end_date=end_d,
        staging_dir=stage_root,
        membership_df=uni_res.membership,
        market=market,
        workers=workers,
        resume=resume,
        on_reconcile_error=on_reconcile_error,
        derive_price_limits=derive_price_limits,
        fetch_suspensions=fetch_suspensions,
        use_baostock=enable_baostock,
        bs_client=bs_client,
        enforce_price_limit_invariant=enforce_price_limit_invariant,
        progress_cb=progress_cb,
    )
    files: dict[str, FileEntry] = dict(mkt_result["files"])

    # Market-only snapshots have no implicit research database.
    corpus_db = stage_root / "research" / "research_corpus.sqlite"
    if with_corpus:
        notify("Building point-in-time research corpus SQLite...")
        corpus_res = build_research_corpus(
            db_path=corpus_db,
            symbols=uni_res.symbols,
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
        src_root = Path(reuse_corpus_from).resolve()
        src_db = src_root / "research" / "research_corpus.sqlite"
        if not src_db.is_file():
            raise FileNotFoundError(f"reuse_corpus_from missing sqlite: {src_db}")
        notify(f"Reusing verified research corpus SQLite from {src_root.name}...")
        corpus_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_db, corpus_db)
        import sqlite3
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
    else:
        research_sources = []
        research_docs = 0

    # Optional Qlib binary compilation
    has_qlib = False
    if with_qlib:
        notify("Compiling Qlib binary columnar view...")
        q_entries = export_qlib_binary(stage_root, stage_root / "qlib" / market, market=market)
        files.update(q_entries)
        has_qlib = True

    universes = sorted(uni_res.membership["universe"].astype(str).unique().tolist()) if not uni_res.membership.empty else []
    coverage = SnapshotCoverage(
        markets=[market],
        universes=universes,
        symbols_count=mkt_result["symbols_count"],
        first_date=mkt_result["first_date"],
        last_date=mkt_result["last_date"],
        membership_mode=uni_res.membership_mode,
        weight_mode=mkt_result["weight_mode"],
        research_sources=research_sources,
        research_docs_count=research_docs,
        has_qlib_binary=has_qlib,
    )
    reconcile_audit = mkt_result["reconciliation_audit"]
    manifest = SnapshotManifest(
        kind="snapshot",
        snapshot_id=snap_id,
        built_at_utc=datetime.now(timezone.utc).isoformat(),
        source_versions={
            "akshare": _pkg_version("akshare"),
            "baostock": _pkg_version("baostock"),
            "pyarrow": _pkg_version("pyarrow"),
            "pyqlib": _pkg_version("pyqlib"),
            "pandas": _pkg_version("pandas"),
        },
        provenance={
            "universe_spec": universe_spec,
            "universe": uni_res.provenance,
            "derive_price_limits": derive_price_limits,
            "on_reconcile_error": on_reconcile_error,
            "baostock_enabled": enable_baostock,
            "hfq_source_overrides": reconcile_audit["hfq_source_overrides"],
            "price_limit_audit": reconcile_audit.get("price_limit_audit"),
            "reconciliation_summary": {
                "total": reconcile_audit["total_symbols"],
                "ok": reconcile_audit["ok_symbols"],
                "quarantined": len(reconcile_audit["quarantined_symbols"]),
                "failed": len(reconcile_audit["failed_symbols"]),
            },
        },
        coverage=coverage,
        parent_snapshot_sha256=parent_snapshot_sha256,
        files=files,
        snapshot_sha256=compute_snapshot_sha256(files),
    )

    # Assemble clean final directory without raw_cache, then atomically rename to out_root
    assemble = out_root.parent / f".assemble-{snap_id}"
    if assemble.exists():
        shutil.rmtree(assemble)
    assemble.mkdir(parents=True)
    try:
        shutil.move(str(stage_root / "market"), str(assemble / "market"))
        if (stage_root / "research").is_dir():
            shutil.move(str(stage_root / "research"), str(assemble / "research"))
        if has_qlib and (stage_root / "qlib").is_dir():
            shutil.move(str(stage_root / "qlib"), str(assemble / "qlib"))
        if (stage_root / "reconciliation_report.json").is_file():
            shutil.copy2(stage_root / "reconciliation_report.json", assemble / "reconciliation_report.json")
        atomic_write_json(assemble / "manifest.json", manifest.model_dump(mode="json"))
        assemble.rename(out_root)
    except BaseException:
        shutil.rmtree(assemble, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)

    notify("Running post-build verification...")
    return verify_snapshot(
        out_root,
        check_qlib=with_qlib,
        check_reconciliation=(on_reconcile_error == "raise"),
    )


def update_snapshot(
    *,
    base_dir: str | Path,
    output_dir: str | Path,
    new_end_date: date | str,
    snapshot_id: str | None = None,
    provider=None,
    workers: int = 4,
    overwrite: bool = False,
    on_reconcile_error: str = "raise",
    with_qlib: bool | None = None,
    with_corpus: bool = False,
    progress_cb=None,
) -> dict:
    """Create a new versioned snapshot extending base_dir through new_end_date while auditing historical immutability."""
    base_root = Path(base_dir).resolve()
    end_d = new_end_date if isinstance(new_end_date, date) else date.fromisoformat(str(new_end_date))
    base_store = LocalSnapshotStore(base_root, verify_hashes=True)
    base_manifest = base_store.manifest
    base_store.close()

    if end_d <= base_manifest.coverage.last_date:
        raise ValueError(f"new_end_date ({end_d}) must be later than base last_date ({base_manifest.coverage.last_date})")

    market = base_manifest.coverage.markets[0]
    universe_spec = str(base_manifest.provenance.get("universe_spec") or "")
    if not universe_spec:
        mem_df = pq.read_table(base_root / "market" / "universe_membership.parquet", columns=["symbol"]).to_pandas()
        universe_spec = ",".join(sorted(mem_df["symbol"].astype(str).unique().tolist()))

    audit = build_snapshot(
        output_dir=output_dir,
        universe_spec=universe_spec,
        start_date=base_manifest.coverage.first_date,
        end_date=end_d,
        snapshot_id=snapshot_id,
        market=market,
        provider=provider,
        workers=workers,
        overwrite=overwrite,
        on_reconcile_error=on_reconcile_error,
        derive_price_limits=bool(base_manifest.provenance.get("derive_price_limits", True)),
        with_qlib=base_manifest.coverage.has_qlib_binary if with_qlib is None else with_qlib,
        with_corpus=with_corpus,
        parent_snapshot_sha256=base_manifest.snapshot_sha256,
        progress_cb=progress_cb,
    )

    # Audit that frozen historical close & hfq_factor up to base last_date were not silently altered
    old_df = pq.read_table(
        base_root / "market" / "market_daily.parquet",
        columns=["symbol", "date", "raw_close", "hfq_factor"],
    ).to_pandas()
    new_df = pq.read_table(
        Path(output_dir).resolve() / "market" / "market_daily.parquet",
        columns=["symbol", "date", "raw_close", "hfq_factor"],
        filters=[("date", "<=", base_manifest.coverage.last_date)],
    ).to_pandas()
    old_df["symbol"] = old_df["symbol"].astype(str)
    new_df["symbol"] = new_df["symbol"].astype(str)
    merged = old_df.merge(new_df, on=["symbol", "date"], suffixes=("_old", "_new"), how="inner")
    for col in ("raw_close", "hfq_factor"):
        a = merged[f"{col}_old"].to_numpy(dtype=float)
        b = merged[f"{col}_new"].to_numpy(dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        if both.any() and not np.allclose(a[both], b[both], rtol=1e-6, atol=1e-4):
            idx = np.where(both & ~np.isclose(a, b, rtol=1e-6, atol=1e-4))[0][0]
            row = merged.iloc[idx]
            raise DataConflict(
                f"upstream historical mutation detected in {col} for {row['symbol']} {row['date']}: "
                f"{row[f'{col}_old']} -> {row[f'{col}_new']}"
            )
    audit["historical_immutability_checked_rows"] = len(merged)
    return audit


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
