"""Publish a new, checksum-bound snapshot from direct unadjusted SIP VWAPs, offline."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa

from quant_bench.data.snapshot import LocalSnapshotStore, verify_snapshot
from quant_bench.data.snapshot.schema import (
    VWAP_FILE, VWAP_SCHEMA, atomic_write_json, atomic_write_parquet, compute_snapshot_sha256, sha256_file,
)


def publish(source, supplement, output, start, end):
    source, supplement, output = map(Path, (source, supplement, output))
    if output.exists():
        raise FileExistsError(output)
    with LocalSnapshotStore(source, verify_hashes=True) as store:
        parent = store.manifest
    if parent.kind != "snapshot" or parent.coverage.markets != ["us"] or VWAP_FILE in parent.files:
        raise ValueError("expected a US snapshot without a VWAP supplement")
    keys = ["symbol", "date"]
    patch = pd.read_csv(supplement, usecols=[*keys, "raw_vwap", "vwap_source"], parse_dates=["date"],
                        converters={"raw_vwap": float})
    if patch.empty or not patch.vwap_source.eq("alpaca_sip_daily_vw").all():
        raise ValueError("expected direct unadjusted historical SIP VWAPs")
    market = source / "market"
    daily = pd.read_parquet(market / "market_daily.parquet", columns=[*keys, "amount", "volume", "suspended"])
    daily["date"] = pd.to_datetime(daily.date)
    missing = daily.loc[daily.date.between(start, end) & daily.amount.isna()
                        & daily.volume.gt(0) & ~daily.suspended, keys]
    members = pd.read_parquet(market / "universe_membership.parquet")
    joined = missing.merge(members.loc[members.universe.eq("sp500") & members.market.eq("us")], on="symbol")
    gaps = joined.loc[joined.date.between(pd.to_datetime(joined.start_date), pd.to_datetime(joined.end_date)), keys]
    aligned = gaps.merge(patch, how="outer", on=keys, indicator=True, validate="one_to_one")
    if not aligned._merge.eq("both").all():
        raise ValueError("supplement must match exactly the missing traded S&P 500 member-days")
    patch["market"] = "us"
    table = pa.Table.from_pandas(patch.sort_values(keys), schema=VWAP_SCHEMA, preserve_index=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".vwap-") as tmp:
        stage = Path(tmp) / "snapshot"
        stage.mkdir()
        for rel in parent.files:
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel, stage / rel)
        files = dict(parent.files)
        files[VWAP_FILE] = atomic_write_parquet(stage / VWAP_FILE, table)
        manifest = parent.model_copy(update=dict(
            snapshot_id=output.name, parent_snapshot_sha256=parent.snapshot_sha256,
            built_at_utc=datetime.now(timezone.utc).isoformat(), builder_version="2.0.3-us-vwap",
            files=files, snapshot_sha256=compute_snapshot_sha256(files),
            provenance={**parent.provenance, "vwap_supplement": {
                "source": "Alpaca SIP 1Day vw, adjustment=raw, asof=-", "start": start, "end": end,
                "input_sha256": sha256_file(supplement), "rows": len(patch), "universe": "sp500",
            }},
        ))
        atomic_write_json(stage / "manifest.json", manifest.model_dump(mode="json"))
        audit = verify_snapshot(stage)
        stage.rename(output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    print(publish(**vars(args)))
