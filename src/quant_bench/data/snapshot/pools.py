"""Read-only unions of index snapshots; parquet predicates are applied in each index."""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable
from .schema import compute_snapshot_sha256

KEYS = {
    "calendar.parquet": ["market", "trade_date"],
    "market_daily.parquet": ["market", "symbol", "date"],
    "vwap_supplement.parquet": ["market", "symbol", "date"],
    "stock_meta_pit.parquet": ["market", "symbol", "effective_date", "available_at"],
    "universe_membership.parquet": ["market", "universe", "symbol", "start_date", "end_date"],
    "suspensions.parquet": ["market", "symbol", "start_date", "end_date", "term", "reason", "source"],
}


def pool_paths(root: Path, indices=None):
    paths = {p.parent.name: p.parent for p in root.glob("*/manifest.json")}
    if not paths:
        return []
    selected = sorted(paths if indices is None else set(indices))
    missing = set(selected) - paths.keys()
    if missing:
        raise DataUnavailable(f"missing index snapshots under {root}: {', '.join(sorted(missing))}")
    return [paths[index] for index in selected]


def pool_manifest(stores):
    first = stores[0].manifest
    files, overrides, symbols = {}, {}, set()
    indices = []
    for store in stores:
        manifest = store.manifest
        index = store.root.name
        if (manifest.coverage.universes != [index] or manifest.coverage.markets != first.coverage.markets
                or manifest.cutoff_date != first.cutoff_date or manifest.kind != first.kind):
            raise DataConflict(f"incompatible calendar, scope or cutoff for {index}")
        market, = first.coverage.markets
        if (manifest.files["market/calendar.parquet"] != first.files["market/calendar.parquet"]
                and not store.calendar(market).equals(stores[0].calendar(market))):
            raise DataConflict(f"index trading calendars differ for {index}")
        indices.append(index)
        files.update({f"{index}/{name}": entry for name, entry in manifest.files.items()})
        overrides.update(manifest.provenance.get("hfq_source_overrides", {}))
        codes = store.read_market_table("universe_membership.parquet", columns=["symbol"])
        symbols.update(codes["symbol"].unique().to_pylist())
    name = "+".join(indices)
    return first.model_copy(update=dict(
        snapshot_id=name, snapshot_sha256=compute_snapshot_sha256(files), files=files,
        parent_snapshot_sha256=None, built_at_utc=max(s.manifest.built_at_utc for s in stores),
        coverage=first.coverage.model_copy(update=dict(universes=indices, symbols_count=len(symbols))),
        provenance=dict(universe_spec=name, hfq_source_overrides=overrides),
    ))


def read_union(stores, name, columns=None, filters=None):
    # Identical calendars and other identical files need only one physical read.
    paths = {}
    for store in stores:
        entry = store.manifest.files.get("market/" + name)
        if entry is not None:
            paths.setdefault(entry.sha256, store.market_dir / name)
    if not paths:
        raise DataUnavailable(f"index snapshots have no {name}")
    if len(paths) == 1:
        return pq.read_table(next(iter(paths.values())), columns=columns, filters=filters)
    keys = KEYS[name]
    needed = list(dict.fromkeys([*keys, *columns])) if columns is not None else None
    tables = [pq.read_table(path, columns=needed, filters=filters) for path in paths.values()]
    table = pa.concat_tables(tables).unify_dictionaries()
    identity = table.select(keys).to_pandas()
    overlap = identity.duplicated(keep=False)
    if overlap.any():
        repeated = table.take(np.flatnonzero(overlap)).to_pandas().drop_duplicates()
        if repeated.duplicated(keys).any():
            raise DataConflict(f"index snapshots disagree on overlapping rows in {name}")
        table = table.filter(~identity.duplicated().to_numpy())
    return table if columns is None else table.select(columns)
