"""Compile and verify Qlib binary columnar datasets from frozen Parquet snapshots (AlphaBench pattern)."""
from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict
from quant_bench.data.snapshot.schema import FileEntry, atomic_write_json, sha256_file

QLIB_FIELD_MAP = (
    ("open", "hfq_open"),
    ("high", "hfq_high"),
    ("low", "hfq_low"),
    ("close", "hfq_close"),
    ("volume", "volume"),
    ("amount", "amount"),
    ("vwap", "hfq_vwap"),
    ("factor", "hfq_factor"),
)


def export_qlib_binary(
    snapshot_root: str | Path,
    output_dir: str | Path,
    *,
    market: str = "cn",
    cutoff_date: date | None = None,
) -> dict[str, FileEntry]:
    """Compile Qlib binary features (<f4 with calendar offset header) from market Parquet tables."""
    root = Path(snapshot_root).resolve()
    out = Path(output_dir).resolve()

    cal_filters = [("market", "==", market)]
    daily_filters = [("market", "==", market)]
    if cutoff_date is not None:
        cal_filters.append(("trade_date", "<=", cutoff_date))
        daily_filters.append(("date", "<=", cutoff_date))

    cal_df = pq.read_table(root / "market" / "calendar.parquet", filters=cal_filters).to_pandas()
    if cal_df.empty:
        raise ValueError(f"no calendar rows for market={market}")
    dates = pd.Index(
        pd.to_datetime(cal_df["trade_date"]).dt.strftime("%Y-%m-%d").sort_values().unique(),
        name="date",
    )

    cols = ["symbol", "date", "suspended", "source_row_missing"] + [src for _, src in QLIB_FIELD_MAP if src != "hfq_vwap"]
    daily = pq.read_table(root / "market" / "market_daily.parquet", columns=cols, filters=daily_filters).to_pandas()
    daily["hfq_vwap"] = daily.amount / daily.volume.where(daily.volume.gt(0)) * daily.hfq_factor
    if daily.empty:
        raise ValueError(f"no market_daily rows for market={market}")
    daily["symbol"] = daily["symbol"].astype(str)
    daily["date_str"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".qlib-stage-") as stage_str:
        target = Path(stage_str) / "qlib"
        for part in ("calendars", "features", "instruments"):
            (target / part).mkdir(parents=True)
        (target / "calendars" / "day.txt").write_text("\n".join(dates) + "\n", encoding="utf-8")

        all_members: list[str] = []
        date_pos = {d: idx for idx, d in enumerate(dates)}

        for sym, grp in daily.groupby("symbol", sort=True):
            frame = grp.sort_values("date_str").set_index("date_str")
            halted = frame["suspended"].fillna(False) | frame["source_row_missing"].fillna(False)
            active = frame.loc[~halted]
            if active.empty:
                continue
            first_d, last_d = active.index[0], active.index[-1]
            start_idx = date_pos[first_d]
            end_idx = date_pos[last_d]
            span = dates[start_idx : end_idx + 1]
            panel = active.reindex(span)
            all_members.append(f"{sym.upper()}\t{first_d}\t{last_d}")

            asset = target / "features" / sym.lower()
            asset.mkdir(parents=True, exist_ok=True)
            for q_name, src_col in QLIB_FIELD_MAP:
                arr = pd.to_numeric(panel[src_col], errors="coerce").to_numpy(dtype=np.float32)
                # Qlib binary format: leading float32 calendar start index + float32 series
                values = np.concatenate(([np.float32(start_idx)], arr)).astype("<f4")
                values.tofile(asset / f"{q_name}.day.bin")

        (target / "instruments" / "all.txt").write_text("\n".join(all_members) + "\n", encoding="utf-8")

        mem_path = root / "market" / "universe_membership.parquet"
        if mem_path.is_file():
            m_filters = [("market", "==", market)]
            if cutoff_date is not None:
                m_filters.append(("start_date", "<=", cutoff_date))
            mem_df = pq.read_table(mem_path, filters=m_filters).to_pandas()
            if not mem_df.empty:
                mem_df["universe"] = mem_df["universe"].astype(str)
                mem_df["symbol"] = mem_df["symbol"].astype(str)
                for uni, grp in mem_df.groupby("universe", sort=True):
                    lines = []
                    for row in grp.sort_values(["symbol", "start_date"]).itertuples(index=False):
                        s_d = pd.Timestamp(row.start_date).date()
                        e_d = pd.Timestamp(row.end_date).date()
                        if cutoff_date is not None:
                            e_d = min(e_d, cutoff_date)
                        if s_d <= e_d:
                            lines.append(f"{row.symbol.upper()}\t{s_d.isoformat()}\t{e_d.isoformat()}")
                    if lines:
                        (target / "instruments" / f"{uni}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        atomic_write_json(
            target / "snapshot.json",
            {
                "market": market,
                "price_basis": "hfq",
                "fields": [q for q, _ in QLIB_FIELD_MAP],
                "first": str(dates[0]),
                "end": str(dates[-1]),
                "dates": len(dates),
                "symbols": len(all_members),
            },
        )
        if out.exists():
            import shutil

            shutil.rmtree(out)
        target.rename(out)

    entries: dict[str, FileEntry] = {}
    for file_path in sorted(p for p in out.rglob("*") if p.is_file()):
        rel = file_path.relative_to(root).as_posix()
        entries[rel] = FileEntry(sha256=sha256_file(file_path), bytes=file_path.stat().st_size, rows=None)
    return entries


def verify_qlib_binary(
    snapshot_root: str | Path,
    qlib_dir: str | Path,
    *,
    market: str = "cn",
    sample_symbols: int = 20,
) -> dict:
    """Verify Qlib D.features output matches market_daily.parquet within float32 tolerance."""
    import qlib
    from qlib.data import D

    root = Path(snapshot_root).resolve()
    qdir = Path(qlib_dir).resolve()
    meta = json.loads((qdir / "snapshot.json").read_text(encoding="utf-8"))
    region = "cn" if market == "cn" else "us"
    qlib.init(provider_uri=str(qdir), region=region, kernels=1)

    daily = pq.read_table(
        root / "market" / "market_daily.parquet",
        columns=["symbol", "date", "hfq_open", "hfq_high", "hfq_low", "hfq_close", "volume", "suspended", "source_row_missing"],
        filters=[("market", "==", market)],
    ).to_pandas()
    daily["symbol"] = daily["symbol"].astype(str)
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    active = daily.loc[~(daily["suspended"].fillna(False) | daily["source_row_missing"].fillna(False))]
    symbols = sorted(active["symbol"].unique())[:sample_symbols]
    if not symbols:
        raise DataConflict("no active symbols to verify in Qlib binary")

    q_fields = ["$open", "$high", "$low", "$close", "$volume"]
    panel = D.features([s.upper() for s in symbols], q_fields, start_time=meta["first"], end_time=meta["end"])
    for sym in symbols:
        exp = active.loc[active["symbol"] == sym].set_index("date").sort_index()
        exp_arr = exp[["hfq_open", "hfq_high", "hfq_low", "hfq_close", "volume"]].to_numpy(dtype=np.float32)
        got = panel.loc[sym.upper()].reindex(exp.index)[q_fields].to_numpy(dtype=np.float32)
        if not np.allclose(got, exp_arr, rtol=1e-5, atol=1e-5, equal_nan=True):
            raise DataConflict(f"Qlib binary parity check failed for {sym}")
    return {"ok": True, "market": market, "checked_symbols": len(symbols), "dates": meta["dates"]}
