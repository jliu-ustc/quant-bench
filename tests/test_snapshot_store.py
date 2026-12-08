import hashlib
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.data.builder import build_snapshot, update_snapshot
from quant_bench.data.market.collector import (
    EX_REFERENCE_OVERRIDES,
    a_share_limit_ratio,
    collect_snapshot,
)
from quant_bench.data.snapshot import LocalSnapshotSkill, LocalSnapshotStore, verify_snapshot
from quant_bench.data.snapshot.schema import MARKET_DAILY_SCHEMA, atomic_write_parquet
from quant_bench.grading import grade_run
from quant_bench.runner import Run
from test_benchmark import sample


class SyntheticBaoStockClient:
    """Deterministic offline BaoStock stub with ex-dividend preclose, full-day halt, and optional mutation."""

    def __init__(
        self,
        *,
        mutate_close_on: str | None = None,
        breach_high_on: tuple[str, str] | None = None,
        st_from: dict[str, str] | None = None,
        ipo_dates: dict[str, str] | None = None,
    ):
        self.dates = pd.bdate_range("2022-11-01", "2025-03-31")
        self.ex_day = pd.Timestamp("2024-07-11")
        self.rec_day = pd.Timestamp("2024-07-10")
        self.halt_day = pd.Timestamp("2024-08-05")
        self.mutate_close_on = mutate_close_on
        self.breach_high_on = breach_high_on
        self.st_from = st_from or {}
        self.ipo_dates = ipo_dates or {}

    def _series_for(self, sym: str):
        seed = int(hashlib.sha256(sym.encode()).hexdigest()[:6], 16)
        rng = np.random.default_rng(seed)
        base = np.round(20.0 * np.cumprod(1 + rng.uniform(-0.015, 0.015, len(self.dates))), 2)
        fac_after = 1.0
        if sym == "sh600000":
            prev_close = float(base[self.dates.get_loc(self.rec_day)])
            fac_after = round(prev_close / (prev_close - 0.10), 6)
        return base, fac_after

    def _run_query(self, fn):
        parent = self

        class StubBS:
            def query_trade_dates(self, start_date, end_date):
                s, e = pd.Timestamp(start_date), pd.Timestamp(end_date)
                return [[str(d.date()), "1"] for d in parent.dates if s <= d <= e]

            def query_history_k_data_plus(self, code, fields, start_date, end_date, frequency, adjustflag):
                assert adjustflag == "3"
                sym = code.replace(".", "")
                base, _ = parent._series_for(sym)
                s, e = pd.Timestamp(start_date), pd.Timestamp(end_date)
                st_start = pd.Timestamp(parent.st_from[sym]) if sym in parent.st_from else None
                rows = []
                prev_c = float(base[0])
                for i, (d, p) in enumerate(zip(parent.dates, base)):
                    close = float(p)
                    if sym == "sh600000" and d >= parent.ex_day:
                        close = round(max(1.0, close - 0.10), 2)
                    if parent.mutate_close_on and str(d.date()) == parent.mutate_close_on:
                        close = round(close + 0.50, 2)
                    pre = round(prev_c - 0.10, 2) if (sym == "sh600000" and d == parent.ex_day) else prev_c
                    if s <= d <= e:
                        if sym == "sh600000" and d == parent.halt_day:
                            rows.append([
                                str(d.date()), f"{prev_c:.2f}", f"{prev_c:.2f}", f"{prev_c:.2f}", f"{prev_c:.2f}",
                                f"{prev_c:.2f}", "0", "0.0", "0", "0",
                            ])
                        else:
                            open_p = round(close * 0.998, 2)
                            high_p = round(max(open_p, close) * 1.005, 2)
                            low_p = round(min(open_p, close) * 0.995, 2)
                            if parent.breach_high_on == (sym, str(d.date())):
                                high_p = round(pre * 1.35, 2)
                            vol = 1000000 + (i % 500) * 100
                            amt = round(vol * close, 2)
                            is_st = "1" if (st_start is not None and d >= st_start) else "0"
                            rows.append([
                                str(d.date()), f"{open_p:.2f}", f"{high_p:.2f}", f"{low_p:.2f}", f"{close:.2f}",
                                f"{pre:.2f}", str(vol), f"{amt:.2f}", "1", is_st,
                            ])
                    if not (sym == "sh600000" and d == parent.halt_day):
                        prev_c = close
                return rows

        return fn(StubBS())

    def fetch_stock_basic(self, sym, cache_dir=None):
        return {"symbol": sym, "ipo_date": self.ipo_dates.get(sym, "2010-01-04"), "out_date": None}

    def fetch_hfq_bars(self, sym, start, end):
        base, fac_after = self._series_for(sym)
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        rows = []
        prev_c = float(base[0])
        for i, (d, p) in enumerate(zip(self.dates, base)):
            close = float(p)
            if sym == "sh600000" and d >= self.ex_day:
                close = round(max(1.0, close - 0.10), 2)
            if self.mutate_close_on and str(d.date()) == self.mutate_close_on:
                close = round(close + 0.50, 2)
            fac = fac_after if (sym == "sh600000" and d >= self.ex_day) else 1.0
            if s <= d <= e:
                if sym == "sh600000" and d == self.halt_day:
                    rows.append({
                        "date": str(d.date()),
                        "open": f"{prev_c * fac:.6f}",
                        "high": f"{prev_c * fac:.6f}",
                        "low": f"{prev_c * fac:.6f}",
                        "close": f"{prev_c * fac:.6f}",
                        "volume": "0",
                    })
                else:
                    open_p = round(close * 0.998, 2)
                    high_p = round(max(open_p, close) * 1.005, 2)
                    low_p = round(min(open_p, close) * 0.995, 2)
                    vol = 1000000 + (i % 500) * 100
                    rows.append({
                        "date": str(d.date()),
                        "open": f"{open_p * fac:.6f}",
                        "high": f"{high_p * fac:.6f}",
                        "low": f"{low_p * fac:.6f}",
                        "close": f"{close * fac:.6f}",
                        "volume": str(vol),
                    })
            if not (sym == "sh600000" and d == self.halt_day):
                prev_c = close
        return rows

    def fetch_hfq_factors(self, sym, end):
        _, fac_after = self._series_for(sym)
        out = [{"date": "2022-11-01", "hfq_factor": "1.0"}]
        if sym == "sh600000":
            out.append({"date": str(self.ex_day.date()), "hfq_factor": f"{fac_after:.6f}"})
        return out


class SnapshotStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.client = SyntheticBaoStockClient()
        self.task = sample("factor").model_copy(
            update={
                "universe": ["sh600000", "sh600036", "sz000001"],
                "train": (date(2024, 1, 2), date(2024, 6, 28)),
                "validation": (date(2024, 7, 1), date(2024, 9, 30)),
                "test": (date(2024, 10, 8), date(2024, 12, 31)),
            }
        )
        self.snap_dir = self.root / "snap-v2"
        self.audit = build_snapshot(
            output_dir=self.snap_dir,
            universe_spec=",".join(self.task.universe),
            start_date=date(2023, 12, 1),
            end_date=date(2024, 12, 31),
            bs_client=self.client,
            workers=1,
            derive_price_limits=True,
            with_qlib=False,
            with_corpus=False,
        )

    def test_sparse_vwap_preserves_daily_data_and_respects_cutoff(self):
        import pyarrow.parquet as pq
        from quant_bench.data.snapshot import materialize_cutoff_view
        from quant_bench.data.snapshot.schema import (
            VWAP_FILE, VWAP_SCHEMA, atomic_write_json, compute_snapshot_sha256,
        )
        from quant_bench.evaluation.alpha158 import vwap

        with LocalSnapshotStore(self.snap_dir) as store:
            manifest = store.manifest
        rel = "market/market_daily.parquet"
        daily = pd.read_parquet(self.snap_dir / rel)
        sym = "sh600000"
        dates = pd.bdate_range("2024-07-11", periods=3, name="date")
        mask = daily.symbol.eq(sym) & daily.date.isin([dates[0].date(), dates[2].date()])
        patch = daily.loc[mask, ["market", "symbol", "date", "raw_close", "hfq_factor"]].copy()
        patch["raw_vwap"] = patch.raw_close
        daily.loc[mask, "amount"] = np.nan
        manifest.files[rel] = atomic_write_parquet(
            self.snap_dir / rel, pa.Table.from_pandas(daily, schema=MARKET_DAILY_SCHEMA, preserve_index=False)
        )

        def install(rows):
            manifest.files[VWAP_FILE] = atomic_write_parquet(
                self.snap_dir / VWAP_FILE, pa.Table.from_pandas(rows, schema=VWAP_SCHEMA, preserve_index=False)
            )
            manifest.snapshot_sha256 = compute_snapshot_sha256(manifest.files)
            atomic_write_json(self.snap_dir / "manifest.json", manifest.model_dump(mode="json"))

        install(patch)
        self.assertEqual(verify_snapshot(self.snap_dir)["checks"]["vwap_supplement"]["rows"], 2)
        with LocalSnapshotStore(self.snap_dir) as store:
            for price in ["raw", "hfq"]:
                panel, _ = store.load_market_panels([sym], dates, research_price=price, portfolio=False)
                q = store.query_bars(sym, dates[0], dates[-1], ["vwap", "amount"], research_price=price)
                self.assertTrue(q.amount.iloc[[0, 2]].isna().all())
                expected = patch.raw_vwap * (patch.hfq_factor if price == "hfq" else 1)
                np.testing.assert_allclose(q.vwap.iloc[[0, 2]], expected)
                np.testing.assert_allclose(vwap(panel), q.vwap)
                self.assertAlmostEqual(panel.raw_vwap.iloc[1], panel.amount.iloc[1] / panel.volume.iloc[1])
        view = self.root / "vwap-view"
        materialize_cutoff_view(self.snap_dir, view, dates[1].date())
        self.assertEqual(pq.read_table(view / VWAP_FILE).column("date").to_pylist(), [dates[0].date()])
        for invalid in (pd.concat([patch, patch]), patch.assign(raw_vwap=-1.0),
                        patch.iloc[:1].assign(date=dates[1].date())):
            install(invalid)
            with self.assertRaises(DataConflict):
                verify_snapshot(self.snap_dir)

    def test_verify_and_tamper_detection(self):
        self.assertTrue(self.audit["checks"]["market_daily"]["ok"])
        self.assertNotIn("corporate_actions", self.audit["checks"])
        with LocalSnapshotStore(self.snap_dir) as store:
            self.assertEqual(store.manifest.schema_version, 2)
            self.assertEqual(
                set(store.manifest.files),
                {f"market/{name}.parquet" for name in ("calendar", "market_daily", "suspensions", "stock_meta_pit", "universe_membership")},
            )
            self.assertIsNone(store.research_store)
        daily = pd.read_parquet(self.snap_dir / "market/market_daily.parquet")
        self.assertEqual(len(daily.columns), 19)
        self.assertEqual(list(daily.columns), MARKET_DAILY_SCHEMA.names)
        self.assertEqual(self.audit["checks"]["suspensions"]["rows"], 1)

        target = self.snap_dir / "market" / "market_daily.parquet"
        original = target.read_bytes()
        corrupted = bytearray(original)
        corrupted[-1] ^= 0xFF
        target.write_bytes(bytes(corrupted))
        with self.assertRaises(DataConflict):
            LocalSnapshotStore(self.snap_dir, verify_hashes=True)
        target.write_bytes(original)
        with LocalSnapshotStore(self.snap_dir, verify_hashes=True) as store:
            self.assertEqual(store.snapshot_sha256, self.audit["snapshot_sha256"])

    def test_quoted_halt_cannot_supply_open_to_open_labels(self):
        from quant_bench.evaluation.metrics import open_to_open_returns
        import pyarrow.parquet as pq

        path = self.snap_dir / "market" / "market_daily.parquet"
        table = pq.read_table(path)
        daily = table.to_pandas()
        sym, day = "sh600036", date(2024, 8, 7)
        mask = daily.symbol.eq(sym) & daily.date.eq(day)
        self.assertEqual(mask.sum(), 1)
        daily.loc[mask, ["volume", "amount"]] = 0.0
        daily.loc[mask, "suspended"] = True
        atomic_write_parquet(path, pa.Table.from_pandas(daily, schema=table.schema, preserve_index=False))
        dates = pd.bdate_range("2024-08-02", "2024-08-12", name="date")
        with LocalSnapshotStore(self.snap_dir, verify_hashes=False) as store:
            self.assertTrue(store.confirmed_open_halt(sym, day))
            bars = store.query_bars(sym, day, day, ["open", "close", "vwap"])
            self.assertTrue(bars[["open", "close", "vwap"]].isna().all().all())
            with self.assertRaises(DataUnavailable):
                store.query_bars(sym, day, day, ["turnover_rate"])
            for portfolio in (False, True):
                panel, controls = store.load_market_panels([sym], dates, research_price="hfq", portfolio=portfolio)
                if portfolio:
                    self.assertTrue(controls.loc[(sym, pd.Timestamp(day)), "suspended"])
                labels = open_to_open_returns(panel)[sym]
                self.assertEqual(labels.isna().tolist(), [False, True, True, True, False])

    def test_freeze_and_grade_snapshot_digest_enforcement(self):
        with LocalSnapshotStore(self.snap_dir, verify_hashes=True) as store:
            run = Run(self.task, LocalSnapshotSkill(store), self.root / "runs", snapshot_store=store)
            try:
                run.defer_grading = True
                run.pin_market()
                run.dispatch("submit_final", {"source": "Ref($close, 1) / $close - 1"}, "freeze-1")
                res = run.finish("completed")
            finally:
                run.close()
            self.assertEqual(res["data_mode"], "snapshot")
            self.assertEqual(res["snapshot_sha256"], store.snapshot_sha256)
            self.assertTrue((run.report.path / "snapshot-ref.json").is_file())

            graded = grade_run(self.task, run.report.path, self.root / "graded", LocalSnapshotSkill(store), snapshot_store=store)
            self.assertEqual(graded["status"], "scored")

            with self.assertRaisesRegex(ValueError, "requires local snapshot"):
                grade_run(self.task, run.report.path, self.root / "graded-fail", LocalSnapshotSkill(store), snapshot_store=None)

    def test_v2_keeps_membership_without_fabricating_weights(self):
        with LocalSnapshotStore(self.snap_dir) as store:
            members = store.universe_members("custom", date(2024, 7, 15))
            self.assertEqual(sorted(members["symbol"].tolist()), sorted(self.task.universe))
            self.assertTrue(members.weight.isna().all())
            with self.assertRaises(DataUnavailable):
                store.query_bars("sh600000", "2024-07-10", "2024-07-11", ["outstanding_share"])

    def test_incremental_update_detects_historical_mutation(self):
        v2_ok = self.root / "snap-v2-ok"
        upd = update_snapshot(
            base_dir=self.snap_dir,
            output_dir=v2_ok,
            new_end_date=date(2025, 2, 28),
            bs_client=self.client,
            workers=1,
        )
        self.assertGreater(upd["historical_immutability_checked_rows"], 100)

        v2_bad = self.root / "snap-v2-bad"
        mutated = SyntheticBaoStockClient(mutate_close_on="2024-05-15")
        with self.assertRaisesRegex(DataConflict, "historical mutation"):
            update_snapshot(
                base_dir=self.snap_dir,
                output_dir=v2_bad,
                new_end_date=date(2025, 2, 28),
                bs_client=mutated,
                workers=1,
            )


class DataQualityFixesTests(unittest.TestCase):
    def test_a_share_limit_ratio_covers_all_boards_reforms_and_st(self):
        self.assertEqual(a_share_limit_ratio("sh688001", date(2020, 1, 2), is_st=False), 0.20)
        self.assertEqual(a_share_limit_ratio("sh689009", date(2024, 4, 25), is_st=False), 0.20)
        self.assertEqual(a_share_limit_ratio("sh688001", date(2024, 4, 25), is_st=True), 0.20)
        self.assertEqual(a_share_limit_ratio("sz300001", date(2020, 8, 21), is_st=False), 0.10)
        self.assertEqual(a_share_limit_ratio("sz300001", date(2020, 8, 24), is_st=False), 0.20)
        self.assertEqual(a_share_limit_ratio("sz302132", date(2025, 3, 10), is_st=False), 0.20)
        self.assertEqual(a_share_limit_ratio("sz301001", date(2025, 3, 10), is_st=True), 0.20)
        self.assertEqual(a_share_limit_ratio("sh600221", date(2021, 12, 6), is_st=True), 0.05)
        self.assertEqual(a_share_limit_ratio("sh600053", date(2026, 7, 3), is_st=True), 0.05)
        self.assertEqual(a_share_limit_ratio("sh600053", date(2026, 7, 6), is_st=True), 0.10)
        self.assertEqual(a_share_limit_ratio("sh600291", date(2022, 5, 18), is_st=True), 0.10)
        self.assertEqual(a_share_limit_ratio("bj430047", date(2024, 1, 2), is_st=False), 0.30)

    def test_price_limit_invariant_rejects_breached_bars(self):
        client = SyntheticBaoStockClient(breach_high_on=("sh600000", "2024-07-15"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(DataConflict, "Price-limit invariant failed"):
                collect_snapshot(
                    output_dir=Path(tmp) / "breached",
                    start_date=date(2024, 7, 1),
                    end_date=date(2024, 7, 25),
                    universe_spec="sh600000",
                    workers=1,
                    client=client,
                )

    def test_ninebot_differential_dividend_override_registered(self):
        self.assertEqual(EX_REFERENCE_OVERRIDES[("sh689009", date(2024, 6, 20))], 59.43)
        self.assertEqual(EX_REFERENCE_OVERRIDES[("sh689009", date(2025, 5, 29))], 41.38)


if __name__ == "__main__":
    unittest.main()
