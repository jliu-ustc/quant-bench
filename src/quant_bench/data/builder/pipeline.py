"""End-to-end offline snapshot build, incremental update, and inspection orchestration."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.data.snapshot.store import LocalSnapshotStore


def build_snapshot(
    *,
    output_dir: str | Path,
    universe_spec: str,
    start_date: date | str,
    end_date: date | str,
    snapshot_id: str | None = None,
    market: str = "cn",
    provider=None,
    workers: int = 1,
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
    """Build a v2.0 frozen market snapshot using the single-source BaoStock collector."""
    from quant_bench.data.market.collector import collect_snapshot

    if market != "cn":
        raise DataUnavailable(f"BaoStock-only collector only supports market='cn' (got {market!r})")
    if with_qlib:
        raise DataUnavailable("Qlib binary export has been removed in v2 price-volume snapshots")

    out_root = Path(output_dir).resolve()
    snap_id = snapshot_id or out_root.name
    cache_dir = (
        Path(staging_dir).resolve() / "raw_cache"
        if staging_dir
        else (out_root.parent / f".staging-{snap_id}" / "raw_cache")
    ) if resume else None

    result = collect_snapshot(
        output_dir=out_root,
        start_date=start_date,
        end_date=end_date,
        universe_spec=universe_spec,
        snapshot_id=snap_id,
        cache_dir=cache_dir,
        workers=workers,
        overwrite=overwrite,
        derive_price_limits=derive_price_limits,
        enforce_price_limit_invariant=enforce_price_limit_invariant,
        with_corpus=with_corpus,
        reuse_corpus_from=reuse_corpus_from,
        corpus_sources=corpus_sources,
        corpus_seeds_path=corpus_seeds_path,
        corpus_max_symbols=corpus_max_symbols,
        corpus_cctv_days=corpus_cctv_days,
        corpus_fetch_pdfs=corpus_fetch_pdfs,
        parent_snapshot_sha256=parent_snapshot_sha256,
        verify=True,
        client=bs_client,
        progress_cb=progress_cb,
    )
    return result["verification"]


def update_snapshot(
    *,
    base_dir: str | Path,
    output_dir: str | Path,
    new_end_date: date | str,
    snapshot_id: str | None = None,
    provider=None,
    workers: int = 1,
    overwrite: bool = False,
    on_reconcile_error: str = "raise",
    with_qlib: bool | None = None,
    with_corpus: bool = False,
    bs_client=None,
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
        workers=workers,
        overwrite=overwrite,
        derive_price_limits=bool(base_manifest.provenance.get("derive_price_limits", True)),
        with_qlib=bool(with_qlib),
        with_corpus=with_corpus,
        bs_client=bs_client,
        parent_snapshot_sha256=base_manifest.snapshot_sha256,
        progress_cb=progress_cb,
    )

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
