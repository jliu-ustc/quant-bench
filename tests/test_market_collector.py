import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from quant_bench.contracts import DataUnavailable
from quant_bench.data.builder import build_snapshot
from quant_bench.data.market.collector import collect_snapshot
from quant_bench.data.snapshot import LocalSnapshotStore
from test_snapshot_store import SyntheticBaoStockClient


class MarketCollectorTests(unittest.TestCase):
    def test_workers_must_be_serial_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "workers must be 1"):
                collect_snapshot(
                    output_dir=Path(tmp) / "bad-workers",
                    start_date=date(2024, 6, 17),
                    end_date=date(2024, 6, 24),
                    universe_spec="sh600000",
                    workers=2,
                    client=SyntheticBaoStockClient(),
                )

    def test_qlib_export_is_rejected_in_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DataUnavailable):
                build_snapshot(
                    output_dir=Path(tmp) / "no-qlib",
                    start_date=date(2024, 6, 17),
                    end_date=date(2024, 6, 24),
                    universe_spec="sh600000",
                    workers=1,
                    with_qlib=True,
                    bs_client=SyntheticBaoStockClient(),
                )

    def test_ipo_no_limit_and_st_5pct_and_suspension_intervals(self):
        client = SyntheticBaoStockClient(
            st_from={"sh600036": "2024-07-15"},
            ipo_dates={"sz000001": "2024-07-01"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "snap-rules"
            res = collect_snapshot(
                output_dir=out,
                start_date=date(2024, 7, 1),
                end_date=date(2024, 8, 15),
                universe_spec="sh600000,sh600036,sz000001",
                cache_dir=Path(tmp) / "cache",
                workers=1,
                client=client,
            )
            self.assertTrue(res["verification"]["checks"]["market_daily"]["ok"])
            md = pq.read_table(out / "market/market_daily.parquet").to_pandas()

            # sz000001 IPO on 2024-07-01 (Main Board registration era >= 2023-04-10) -> first 5 sessions have no_price_limit=True
            ipo_rows = md[md["symbol"] == "sz000001"].sort_values("date").head(6)
            self.assertEqual(ipo_rows["no_price_limit"].tolist(), [True, True, True, True, True, False])
            self.assertTrue(ipo_rows.iloc[:5]["limit_up"].isna().all())
            self.assertTrue(ipo_rows.iloc[5]["limit_up"] > 0)

            # sh600036 becomes ST on 2024-07-15 -> PIT metadata reflects is_st transition
            with LocalSnapshotStore(out) as store:
                meta_before = store.stock_meta_as_of(["sh600036"], date(2024, 7, 12))
                meta_after = store.stock_meta_as_of(["sh600036"], date(2024, 7, 15))
                self.assertFalse(bool(meta_before.loc["sh600036", "is_st"]))
                self.assertTrue(bool(meta_after.loc["sh600036", "is_st"]))

            # sh600000 halted on 2024-08-05 -> collapsed into suspensions.parquet
            susp = pq.read_table(out / "market/suspensions.parquet").to_pandas()
            self.assertEqual(len(susp), 1)
            self.assertEqual(str(susp.loc[0, "symbol"]), "sh600000")
            self.assertEqual(str(susp.loc[0, "start_date"]), "2024-08-05")
            self.assertEqual(str(susp.loc[0, "source"]), "baostock_tradestatus")

    def test_cli_script_help_runs_cleanly(self):
        script = Path(__file__).resolve().parent.parent / "scripts" / "collect_market_data.py"
        out = subprocess.check_output([sys.executable, str(script), "--help"], text=True)
        self.assertIn("--workers", out)
        self.assertIn("csi300+csi500", out)


if __name__ == "__main__":
    unittest.main()
