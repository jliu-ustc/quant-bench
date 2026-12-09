# === Snapshot builder ===
"""End-to-end offline snapshot build, incremental update, and inspection orchestration."""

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
    workers: int = 1,
    resume: bool = True,
    overwrite: bool = False,
    derive_price_limits: bool = True,
    bs_client=None,
    enforce_price_limit_invariant: bool = True,
    with_corpus: bool = False,
    reuse_corpus_from: str | Path | None = None,
    corpus_sources: list[str] | None = None,
    corpus_seeds_path: Path | None = None,
    corpus_max_symbols: int | None = None,
    corpus_cctv_days: int = 30,
    corpus_fetch_pdfs: bool = False,
    staging_dir: str | Path | None = None,
    parent_snapshot_sha256: str | None = None,
    progress_cb=None,
) -> dict:
    """Build a v2.0 frozen market snapshot using the single-source BaoStock collector."""
    from quant_bench.collect.market_cn import collect_snapshot

    if market == "us":
        from quant_bench.collect.market_us import collect_snapshot as collect_us
        result = collect_us(output_dir=output_dir, universe_spec=universe_spec, start_date=start_date,
                            end_date=end_date, workers=workers, overwrite=overwrite, snapshot_id=snapshot_id,
                            cache_dir=Path(staging_dir) / "raw_cache" if staging_dir else None,
                            progress_cb=progress_cb, parent_snapshot_sha256=parent_snapshot_sha256)
        return result
    if market != "cn":
        raise DataUnavailable(f"BaoStock-only collector only supports market='cn' (got {market!r})")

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
    workers: int = 1,
    overwrite: bool = False,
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
        mem_df = base_store.read_market_table("universe_membership.parquet", columns=["symbol"]).to_pandas()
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
        with_corpus=with_corpus,
        bs_client=bs_client,
        parent_snapshot_sha256=base_manifest.snapshot_sha256,
        progress_cb=progress_cb,
    )

    old_df = base_store.read_market_table(
        "market_daily.parquet",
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




def _market_window(source, dest, market, universe, start, end, name):
    from datetime import datetime, timezone
    import pyarrow as pa
    import pandas as pd
    from quant_bench.data.snapshot import schema
    from quant_bench.data.snapshot.store import metadata_through

    tokens = [token.strip() for token in universe.lower().replace(",", "+").split("+")]
    indices = {"cn": {"csi300", "csi500"}, "us": {"sp500"}}[market]
    indexed = bool(indices.intersection(tokens))
    if indexed and not set(tokens) <= indices:
        raise ValueError("choose indices or stock codes separately")
    with LocalSnapshotStore(source, indices=tuple(tokens) if indexed else None) as store:
        parent = store.manifest
        if market not in parent.coverage.markets:
            raise ValueError("market differs from the input snapshot")
        # Manifests can cover calendar dates or just their first and last sessions.
        requested = parent.provenance.get("collection", parent.provenance)
        lo = min(parent.coverage.first_date, date.fromisoformat(str(requested.get("start", requested.get("start_date", parent.coverage.first_date)))))
        hi = max(parent.coverage.last_date, date.fromisoformat(str(requested.get("end", requested.get("end_date", parent.coverage.last_date)))))
        if start > hi or end < lo:
            raise ValueError("requested window outside input snapshot")
        cal = store.read_market_table("calendar.parquet", filters=[("market", "=", market),
                                     ("trade_date", ">=", start), ("trade_date", "<=", end)]).to_pandas()
        if cal.empty:
            raise ValueError("no trading sessions in requested window")
        if start < lo or end > hi:
            # The archived manifest guarantees coverage only inside its own bounds.
            raise ValueError(f"input snapshot covers {lo} through {hi}; requested {start} through {end}")
        first, last = cal.trade_date.min(), cal.trade_date.max()
        if indexed:
            members = store.read_market_table("universe_membership.parquet", filters=[
                ("market", "=", market), ("universe", "in", tokens), ("start_date", "<=", last),
                ("end_date", ">=", first)]).to_pandas()
            if set(tokens) != set(members.universe):
                raise ValueError("input snapshot lacks requested index membership")
            symbols = sorted(set(members.symbol))
        else:
            symbols = sorted({schema.normalize_symbol(s, market) for s in tokens})
            members = pd.DataFrame(dict(universe="custom", market=market, symbol=symbols,
                                        start_date=first, end_date=last))
        files = {}
        tables = dict(schema.TABLE_SCHEMAS)
        if store.has_market_table("vwap_supplement.parquet"):
            tables[schema.VWAP_FILE] = schema.VWAP_SCHEMA
        for rel, table_schema in tables.items():
            filename = Path(rel).name
            if filename == "universe_membership.parquet":
                frame = members.copy()
            elif filename == "calendar.parquet":
                frame = cal
            else:
                if not store.has_market_table(filename):
                    continue
                filters = [("market", "=", market), ("symbol", "in", symbols)]
                if "date" in table_schema.names:
                    filters.extend([("date", ">=", first), ("date", "<=", last)])
                elif "start_date" in table_schema.names:
                    filters.extend([("start_date", "<=", last), ("end_date", ">=", first)])
                else:
                    filters.append(("effective_date", "<=", last))
                frame = store.read_market_table(filename, filters=filters).to_pandas()
                if filename == "stock_meta_pit.parquet":
                    frame = metadata_through(frame, last)
                if filename == "market_daily.parquet" and set(frame.symbol) != set(symbols):
                    raise ValueError("requested stock prices missing from input snapshot")
            if "start_date" in frame and len(frame):
                frame["start_date"] = frame.start_date.map(lambda d: max(d, first))
                frame["end_date"] = frame.end_date.map(lambda d: min(d, last))
            files[rel] = schema.atomic_write_parquet(dest / rel, pa.Table.from_pandas(
                frame, schema=table_schema, preserve_index=False))
        coverage = parent.coverage.model_copy(update=dict(universes=sorted(set(members.universe)),
            first_date=first, last_date=last, symbols_count=len(symbols), research_sources=[],
            research_docs_count=0, membership_mode=parent.coverage.membership_mode if indexed else "explicit_universe"))
        manifest = parent.model_copy(update=dict(snapshot_id=name, coverage=coverage, files=files,
            parent_snapshot_sha256=parent.snapshot_sha256, snapshot_sha256=schema.compute_snapshot_sha256(files),
            built_at_utc=datetime.now(timezone.utc).isoformat(), provenance={**parent.provenance,
            "universe_spec": universe, "start_date": str(start), "end_date": str(end)}))
        schema.atomic_write_json(dest / "manifest.json", manifest.model_dump(mode="json"))


def _collect_resource(kind, spec, base, dest, cache, market, symbols, start, end):
    from datetime import datetime, time
    from types import SimpleNamespace
    from zoneinfo import ZoneInfo
    from quant_bench.data.snapshot.corpus import CorpusWriter, RESEARCH_SOURCES
    from quant_bench.data.snapshot.financials import copy_window
    from quant_bench.data.snapshot.schema import dt_to_utc_us

    zone = ZoneInfo("Asia/Shanghai" if market == "cn" else "America/New_York")
    first, last = datetime.combine(start, time.min, zone), datetime.combine(end, time.max, zone)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if "path" in spec:
        path = (base / spec["path"]).resolve(strict=True)
        if kind == "financials":
            return copy_window(path, dest, market, start, end, symbols)
        with CorpusWriter(dest) as writer:
            writer.copy_sources(path, RESEARCH_SOURCES[kind],
                                bounds=(dt_to_utc_us(first), dt_to_utc_us(last)), symbols=symbols)
            return sum(writer.finalize().values())
    source = spec["source"]
    cache.mkdir(parents=True, exist_ok=True)
    product = cache / (kind + ".sqlite")
    if kind == "financials":
        from .financials import collect_sec, collect_tushare
        if not product.exists():
            if source == "tushare":
                collect_tushare([s[2:] + "." + s[:2].upper() for s in symbols], start, end, product)
            else:
                issuers = spec.get("issuers", {})
                if set(issuers) != set(symbols) or not spec.get("contact"):
                    raise ValueError("SEC requires contact and a ticker-to-CIK mapping for the requested stocks")
                collect_sec(issuers, start, end, product, spec["contact"])
        return copy_window(product, dest, market, start, end, symbols)
    if kind == "news":
        from .news import build, collect_eastmoney
        if not product.exists():
            args = SimpleNamespace(start=start, end=end, output=product, base=None, retry=False,
                                   symbols=symbols, aliases=None, retry_failed=True, interval=1)
            (build if source == "cctv" else collect_eastmoney)(args)
        return _collect_resource(kind, {"path": str(product)}, base, dest, cache, market, symbols, start, end)
    from .corpus import collect_documents
    return collect_documents(kind, spec, symbols, first, last, dest)


def collect_config(config_path):
    """Assemble requested resources privately and publish the verified snapshot as one directory."""
    import fcntl
    import hashlib
    import json
    from tempfile import TemporaryDirectory
    import yaml
    from quant_bench.data.snapshot import schema
    from quant_bench.data.snapshot.corpus import RESEARCH_SOURCES
    from quant_bench.data.snapshot.verify import verify_snapshot

    path = Path(config_path).resolve()
    cfg = yaml.safe_load(path.read_text())
    required = {"output", "market", "universe", "start", "end", "data"}
    if not isinstance(cfg, dict) or not required <= cfg.keys() or cfg.keys() - required - {"workers"}:
        raise ValueError("expected output, market, universe, start, end, data and optional workers")
    market, scopes = cfg["market"], cfg["universe"]
    if isinstance(scopes, list) and not all(isinstance(s, str) and s.strip() for s in scopes):
        raise ValueError("universe must contain stock codes or index names")
    universe = ",".join(scopes) if isinstance(scopes, list) else scopes
    start, end = date.fromisoformat(str(cfg["start"])), date.fromisoformat(str(cfg["end"]))
    workers = cfg.get("workers", 1)
    data = cfg["data"]
    if (market not in {"cn", "us"} or not isinstance(universe, str) or not universe.strip() or end < start
            or type(workers) is not int or workers < 1 or not isinstance(data, dict) or "market" not in data):
        raise ValueError("invalid market, universe, date range, workers or data.market")
    providers = {"market": {"baostock" if market == "cn" else "us_daily"},
                 "news": {"eastmoney", "cctv"} if market == "cn" else set(),
                 "financials": {"tushare" if market == "cn" else "sec"},
                 "papers": {"arxiv", "openreview"},
                 "code": {"github"},
                 "announcements": {"cninfo"} if market == "cn" else set(),
                 "reports": {"eastmoney"} if market == "cn" else set()}
    for kind, spec in data.items():
        if kind not in {"market", "financials", *RESEARCH_SOURCES} or not isinstance(spec, dict):
            raise ValueError(f"unknown data resource {kind!r}")
        if "path" in spec:
            if set(spec) != {"path"} or not isinstance(spec["path"], str) or not spec["path"].strip():
                raise ValueError(f"{kind}: choose exactly one of source or path")
            continue
        source = spec.get("source")
        if source not in providers.get(kind, set()):
            raise ValueError(f"unsupported {market} {kind} source {source!r}; an existing path is also supported")
        options = {"papers": {"queries", "limit"}, "code": {"queries"}}.get(kind, set())
        if source == "sec":
            options = {"issuers", "contact"}
        if set(spec) - options - {"source"}:
            raise ValueError(f"unknown options for {kind}")
        if kind == "papers" and (type(spec.get("limit", 8)) is not int or spec.get("limit", 8) < 1):
            raise ValueError("papers.limit must be a positive per-query result limit")
        if kind in {"papers", "code"} and (not isinstance(spec.get("queries"), list) or not spec["queries"]
                                or not all(isinstance(q, str) and q.strip() for q in spec["queries"])):
            raise ValueError(f"{kind}.queries must contain at least one query")

    if not isinstance(cfg["output"], str) or not cfg["output"].strip():
        raise ValueError("output must be a directory path")
    output = (path.parent / cfg["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(cfg, default=str, sort_keys=True).encode()).hexdigest()[:16]
    work = output.parent / ("." + output.name + ".collect")
    work.mkdir(exist_ok=True)
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        cache = work / key
        with TemporaryDirectory(dir=work) as tmp:
            dest = Path(tmp) / "snapshot"
            if "path" in data["market"]:
                _market_window(path.parent / data["market"]["path"], dest, market, universe, start, end, output.name)
            else:
                build_snapshot(output_dir=dest, universe_spec=universe, start_date=start, end_date=end,
                               market=market, workers=workers, staging_dir=cache / "market", snapshot_id=output.name)
            with LocalSnapshotStore(dest) as store:
                manifest = store.manifest
                symbols = store.read_market_table("market_daily.parquet", columns=["symbol"])["symbol"].unique().to_pylist()
            counts, sources = {}, set()
            for kind, spec in data.items():
                if kind == "market":
                    continue
                rel = f"research/{kind}.sqlite"
                target = dest / rel
                counts[kind] = _collect_resource(kind, spec, path.parent, target, cache / kind, market,
                                                 symbols, start, end)
                manifest.files[rel] = schema.FileEntry(bytes=target.stat().st_size, rows=counts[kind],
                                                      sha256=schema.sha256_file(target))
                if kind != "financials":
                    import sqlite3
                    from contextlib import closing
                    with closing(sqlite3.connect(target)) as db:
                        sources.update(s for s, in db.execute("SELECT DISTINCT source FROM documents"))
            manifest.coverage.research_sources = sorted(sources)
            manifest.coverage.research_docs_count = sum(n for k,n in counts.items() if k != "financials")
            manifest.provenance["collection"] = {"start": str(start), "end": str(end),
                "universe": universe, "data": {k: v.get("source", "local") for k,v in data.items()}}
            manifest.snapshot_sha256 = schema.compute_snapshot_sha256(manifest.files)
            schema.atomic_write_json(dest / "manifest.json", manifest.model_dump(mode="json"))
            verify_snapshot(dest)
            dest.rename(output)
    return {"output": str(output), "snapshot_sha256": manifest.snapshot_sha256,
            "coverage": manifest.coverage.model_dump(mode="json"), "research_rows": counts}
