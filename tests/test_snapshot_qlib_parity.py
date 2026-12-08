import tempfile
import time
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from quant_bench.data.builder import build_snapshot
from quant_bench.data.builder.qlib_export import verify_qlib_binary
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.data.snapshot.corpus import CorpusWriter
from quant_bench.data.snapshot.schema import (
    CALENDAR_SCHEMA,
    CORPORATE_ACTIONS_SCHEMA,
    MARKET_DAILY_SCHEMA,
    SUSPENSIONS_SCHEMA,
    FileEntry,
    SnapshotCoverage,
    SnapshotManifest,
    atomic_write_json,
    atomic_write_parquet,
    compute_snapshot_sha256,
    sha256_file,
)
from test_snapshot_store import SyntheticMarketProvider


class SnapshotQlibParityAndPerfTests(unittest.TestCase):
    def test_qlib_binary_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snap-qlib"
            audit = build_snapshot(
                output_dir=snap_dir,
                universe_spec="sh600000,sh600036,sz000001",
                start_date=date(2024, 1, 2),
                end_date=date(2024, 12, 31),
                provider=SyntheticMarketProvider(),
                workers=2,
                with_qlib=True,
                with_corpus=False,
            )
            self.assertTrue(audit["checks"]["qlib_binary"]["cn"]["ok"])
            res = verify_qlib_binary(snap_dir, snap_dir / "qlib/cn", market="cn")
            self.assertEqual(res["checked_symbols"], 3)

    def test_500_symbol_parquet_retrieval_efficiency(self):
        """Benchmark 500 symbols x 500 trading days (~250k rows) storage size and read latency."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "perf-snap"
            (root / "market").mkdir(parents=True)
            dates = pd.bdate_range("2023-01-03", periods=500)
            symbols = [f"sh{600000 + i:06d}" for i in range(500)]
            n_sym, n_d = len(symbols), len(dates)
            rng = np.random.default_rng(42)
            closes = np.round(rng.uniform(5.0, 100.0, size=n_sym * n_d), 2)
            vols = rng.integers(1000, 1_000_000, size=n_sym * n_d).astype(float)

            daily_df = pd.DataFrame({
                "market": "cn",
                "symbol": np.repeat(symbols, n_d),
                "date": np.tile(dates.date, n_sym),
                "raw_open": closes * 0.995,
                "raw_high": closes * 1.01,
                "raw_low": closes * 0.99,
                "raw_close": closes,
                "volume": vols,
                "amount": closes * vols,
                "outstanding_share": 1e8,
                "turnover_rate": vols / 1e8,
                "hfq_open": closes * 0.995,
                "hfq_high": closes * 1.01,
                "hfq_low": closes * 0.99,
                "hfq_close": closes,
                "hfq_factor": 1.0,
                "hfq_vwap": closes,
                "limit_up": closes * 1.1,
                "limit_down": closes * 0.9,
                "no_price_limit": False,
                "suspended": False,
                "source_row_missing": False,
                "reference_close": closes,
            })
            files = {}
            files["market/calendar.parquet"] = atomic_write_parquet(
                root / "market/calendar.parquet",
                pa.Table.from_pandas(pd.DataFrame({"market": "cn", "trade_date": dates.date}), schema=CALENDAR_SCHEMA, preserve_index=False),
            )
            files["market/market_daily.parquet"] = atomic_write_parquet(
                root / "market/market_daily.parquet",
                pa.Table.from_pandas(daily_df, schema=MARKET_DAILY_SCHEMA, preserve_index=False),
            )
            files["market/corporate_actions.parquet"] = atomic_write_parquet(
                root / "market/corporate_actions.parquet",
                pa.Table.from_pandas(pd.DataFrame(columns=[f.name for f in CORPORATE_ACTIONS_SCHEMA]), schema=CORPORATE_ACTIONS_SCHEMA, preserve_index=False),
            )
            files["market/suspensions.parquet"] = atomic_write_parquet(
                root / "market/suspensions.parquet",
                pa.Table.from_pandas(pd.DataFrame(columns=[f.name for f in SUSPENSIONS_SCHEMA]), schema=SUSPENSIONS_SCHEMA, preserve_index=False),
            )
            db = root / "research/research_corpus.sqlite"
            with CorpusWriter(db) as w:
                w.finalize()
            files["research/research_corpus.sqlite"] = FileEntry(sha256=sha256_file(db), bytes=db.stat().st_size, rows=0)
            manifest = SnapshotManifest(
                snapshot_id="perf-500",
                built_at_utc=datetime.now(timezone.utc).isoformat(),
                coverage=SnapshotCoverage(markets=["cn"], symbols_count=500, first_date=dates[0].date(), last_date=dates[-1].date()),
                files=files,
                snapshot_sha256=compute_snapshot_sha256(files),
            )
            atomic_write_json(root / "manifest.json", manifest.model_dump(mode="json"))

            # Verify compact disk footprint (< 30 MB for 250k rows)
            parquet_mb = (root / "market/market_daily.parquet").stat().st_size / (1024 * 1024)
            self.assertLess(parquet_mb, 30.0)

            with LocalSnapshotStore(root, verify_hashes=True) as store:
                # 1. Single-symbol MCP get_data latency
                t0 = time.perf_counter()
                one = store.query_bars("sh600250", dates[0].date(), dates[-1].date(), ["open", "close", "volume"])
                t_single = time.perf_counter() - t0
                self.assertEqual(len(one), 500)
                self.assertLess(t_single, 0.25)

                # 2. Full 500-symbol x 250-day partition load latency
                t1 = time.perf_counter()
                panel, _ = store.load_market_panels(symbols, dates[:250], research_price="hfq", portfolio=False)
                t_bulk = time.perf_counter() - t1
                self.assertEqual(len(panel), 500 * 250)
                self.assertLess(t_bulk, 3.0)


if __name__ == "__main__":
    unittest.main()
