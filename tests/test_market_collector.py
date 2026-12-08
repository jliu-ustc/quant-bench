import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

from quant_bench.contracts import DataUnavailable
from quant_bench.data.snapshot.build import build_snapshot
from quant_bench.data.market.cn import collect_snapshot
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

    def test_empty_status_row_on_delisting_date(self):
        from unittest.mock import patch
        from quant_bench.data.market import cn

        client = SyntheticBaoStockClient()
        original = cn.fetch_raw_bars
        day = "2024-08-05"

        def with_status_record(backend, sym, first, last, cache):
            rows = original(backend, sym, first, last, cache)
            return [dict(row, open="",high="",low="",close="",volume="",amount="",tradestatus="0")
                    if row["date"] == day else row for row in rows]

        metadata = dict(symbol="sh600000",ipo_date="2010-01-04",out_date=day)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cn,"fetch_raw_bars",side_effect=with_status_record), patch.object(
                client,"fetch_stock_basic",return_value=metadata):
            out = Path(tmp)/"status"
            collect_snapshot(output_dir=out, start_date="2024-08-01",end_date=day,universe_spec="sh600000",client=client)
            daily = pq.read_table(out/"market/market_daily.parquet").to_pandas()
            row = daily.loc[daily.date.astype(str) == day].iloc[0]
            self.assertTrue(row.source_row_missing)
            self.assertFalse(row.suspended)

    def test_cli_script_help_runs_cleanly(self):
        out = subprocess.check_output([sys.executable, "-m", "quant_bench.cli", "snapshot", "build", "--help"], text=True)
        self.assertIn("--workers", out)
        self.assertIn("csi300+csi500", out)


if __name__ == "__main__":
    unittest.main()
