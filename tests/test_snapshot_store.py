import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from datetime import date, datetime, time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.data.builder import build_snapshot, update_snapshot
from quant_bench.data.policy import BARS, CALENDAR, SHANGHAI, BAOSTOCK_HFQ
from quant_bench.data.session import Session
from quant_bench.data.snapshot import LocalSnapshotSkill, LocalSnapshotStore, verify_snapshot
from quant_bench.data.snapshot.schema import (
    CORPORATE_ACTIONS_SCHEMA, FUNDAMENTALS_PIT_SCHEMA, MARKET_DAILY_SCHEMA, UNIVERSE_WEIGHTS_SCHEMA,
    atomic_write_parquet, compute_snapshot_sha256, atomic_write_json,
)
from quant_bench.data.suspensions import REPORT as SUSP_REPORT
from quant_bench.grading import grade_run
from quant_bench.runner import Run
from test_benchmark import sample


class SyntheticMarketProvider:
    """Deterministic offline provider with ex-dividend adjustment, suspension, amount, and outstanding_share."""

    def __init__(self, *, mutate_close_on: str | None = None):
        self.dates = pd.bdate_range("2022-11-01", "2025-03-31")
        self.ex_day = pd.Timestamp("2024-07-11")
        self.rec_day = pd.Timestamp("2024-07-10")
        self.halt_day = pd.Timestamp("2024-08-05")
        self.mutate_close_on = mutate_close_on

    def fetch(self, name, params):
        if name == CALENDAR:
            return [{"trade_date": str(d.date())} for d in self.dates]
        if name == "stock_dividend_cninfo":
            if params["symbol"] == "600000":
                return [{
                    "实施方案公告日期": "2024-07-01",
                    "股权登记日": str(self.rec_day.date()),
                    "除权日": str(self.ex_day.date()),
                    "派息日": str(self.ex_day.date()),
                    "报告时间": "2023年报",
                    "分红类型": "年度分红",
                    "派息比例": 1.0,  # 0.10 CNY/share
                    "送股比例": 0.0,
                    "转增比例": 0.0,
                }]
            return []
        if name == SUSP_REPORT:
            if params["date"] == self.halt_day.strftime("%Y%m%d"):
                return [{
                    "代码": "600000",
                    "所属市场": "上交所主板",
                    "停牌时间": str(self.halt_day.date()),
                    "停牌截止时间": str(self.halt_day.date()),
                    "停牌期限": "停牌一天",
                    "停牌原因": "重大事项",
                }]
            return []
        if name == BARS:
            sym = params["symbol"]
            seed = int(hashlib.sha256(sym.encode()).hexdigest()[:6], 16)
            rng = np.random.default_rng(seed)
            base_prices = np.round(20.0 * np.cumprod(1 + rng.uniform(-0.015, 0.015, len(self.dates))), 2)
            # Compute exact factor jump for sh600000 on ex_day
            fac_after = 1.0
            if sym == "sh600000":
                prev_idx = self.dates.get_loc(self.rec_day)
                prev_close = float(base_prices[prev_idx])
                fac_after = prev_close / (prev_close - 0.10)
            if params.get("adjust") == "hfq-factor":
                out = [{"date": "2022-11-01", "hfq_factor": 1.0}]
                if sym == "sh600000":
                    out.append({"date": str(self.ex_day.date()), "hfq_factor": fac_after})
                return out
            adjust = params.get("adjust", "")
            rows = []
            for d, p in zip(self.dates, base_prices):
                ds = d.strftime("%Y%m%d")
                if not (params["start_date"] <= ds <= params["end_date"]):
                    continue
                if sym == "sh600000" and d == self.halt_day:
                    continue
                close = float(p)
                if self.mutate_close_on == str(d.date()) and sym == "sh600000":
                    close = round(close + 1.5, 2)
                factor = fac_after if (sym == "sh600000" and d >= self.ex_day) else 1.0
                scale = factor if adjust == "hfq" else 1.0
                o = round(close * 0.99 * scale, 2)
                h = round(close * 1.01 * scale, 2)
                l = round(close * 0.98 * scale, 2)
                c = round(close * scale, 2)
                vol = 10000.0
                rows.append({
                    "date": str(d.date()),
                    "open": o,
                    "high": max(o, h, c),
                    "low": min(o, l, c),
                    "close": c,
                    "volume": vol,
                    "amount": round(close * vol, 2),
                    "outstanding_share": 1_000_000.0,
                    "turnover": 0.01,
                })
            return rows
        raise DataUnavailable(f"unexpected interface {name}")


class SnapshotStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = sample("portfolio").model_copy(
            update={
                "universe": ["sh600000", "sh600036", "sz000001"],
                "train": (date(2024, 1, 2), date(2024, 6, 28)),
                "validation": (date(2024, 7, 1), date(2024, 9, 30)),
                "test": (date(2024, 10, 8), date(2024, 12, 31)),
            }
        )
        self.provider = SyntheticMarketProvider()
        self.snap_dir = self.root / "snap-v1"
        self.audit = build_snapshot(
            output_dir=self.snap_dir,
            universe_spec=",".join(self.task.universe),
            start_date=date(2023, 12, 1),
            end_date=date(2024, 12, 31),
            provider=self.provider,
            workers=2,
            on_reconcile_error="raise",
            derive_price_limits=False,
            with_qlib=False,
            with_corpus=False,
        )

    def test_v1_corporate_actions_fundamentals_and_weights_remain_readable(self):
        path = self.snap_dir / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["schema_version"] = 1
        def add(name, rows, schema):
            rel = f"market/{name}.parquet"
            entry = atomic_write_parquet(self.snap_dir / rel, pa.Table.from_pylist(rows, schema=schema))
            manifest["files"][rel] = entry.model_dump(mode="json")
        add("corporate_actions", [dict(
            market="cn", symbol="sh600000", ex_date=date(2024, 7, 11), record_date=date(2024, 7, 10),
            pay_date=date(2024, 7, 15), cash_per_share="0.1", shares_per_share="0",
        )], CORPORATE_ACTIONS_SCHEMA)
        add("fundamentals_pit", [dict(
            market="cn", symbol="sh600000", effective_date=date(2024, 7, 11),
            available_at="2024-07-11T15:00:00+08:00", circ_mv=100.0,
        )], FUNDAMENTALS_PIT_SCHEMA)
        add("universe_weights", [dict(universe="custom", symbol=s, date=date(2024, 7, 15), weight=1/3)
                                 for s in self.task.universe], UNIVERSE_WEIGHTS_SCHEMA)
        manifest["snapshot_sha256"] = compute_snapshot_sha256(manifest["files"])
        atomic_write_json(path, manifest)
        with LocalSnapshotStore(self.snap_dir) as store:
            row, = LocalSnapshotSkill(store).fetch("stock_dividend_cninfo", {"symbol": "600000"})
            self.assertEqual(row["派息日"], "2024-07-15")
            self.assertIsNone(row["红股上市日"])
            members = store.universe_members("custom", date(2024, 7, 15))
            self.assertAlmostEqual(float(members["weight"].sum()), 1.0)
            dates = pd.date_range("2024-07-10", periods=2)
            facts = store.fundamentals_as_of(["sh600000"], dates, fields=["circ_mv"])
            np.testing.assert_allclose(facts.circ_mv, [np.nan, 100.0])

    def test_verify_and_tamper_detection(self):
        self.assertTrue(self.audit["checks"]["market_daily"]["ok"])
        self.assertNotIn("corporate_actions", self.audit["checks"])
        with LocalSnapshotStore(self.snap_dir) as store:
            self.assertEqual(store.manifest.schema_version, 2)
            self.assertEqual(set(store.manifest.files), {
                f"market/{name}.parquet" for name in
                ("calendar", "market_daily", "suspensions", "stock_meta_pit", "universe_membership")
            })
            self.assertIsNone(store.research_store)
        daily = pd.read_parquet(self.snap_dir / "market/market_daily.parquet")
        self.assertEqual(len(daily.columns), 19)
        self.assertEqual(list(daily.columns), MARKET_DAILY_SCHEMA.names)
        self.assertEqual(self.audit["checks"]["suspensions"]["rows"], 1)

        # Corrupt 1 byte in market_daily.parquet and verify DataConflict is raised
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

    def test_numerical_parity_with_legacy_session(self):
        events_snap, events_legacy = [], []
        with LocalSnapshotStore(self.snap_dir, verify_hashes=True) as store:
            s_snap = Session(self.task, LocalSnapshotSkill(store), lambda *a, **kw: events_snap.append(a), snapshot_store=store)
            s_leg = Session(self.task, self.provider, lambda *a, **kw: events_legacy.append(a))

            for period in ("train", "validation", "test"):
                p_snap = s_snap.partition(period)
                p_leg = s_leg.partition(period)
                self.assertEqual(list(p_snap.index), list(p_leg.index))
                for col in ("open", "high", "low", "close", "volume", "hfq_factor", "amount"):
                    np.testing.assert_allclose(
                        p_snap[col].to_numpy(dtype=float),
                        p_leg[col].to_numpy(dtype=float),
                        rtol=1e-7,
                        atol=1e-7,
                        equal_nan=True,
                    )

            for col in ("raw_open", "source_row_missing"):
                np.testing.assert_allclose(s_snap.partition("validation")[col], s_leg.partition("validation")[col],
                                           equal_nan=True)
            self.assertNotIn("distributions", s_snap.partition("validation"))
            self.assertTrue(s_snap.confirmed_open_halt("sh600000", pd.Timestamp("2024-08-05"), True))
            self.assertFalse(s_snap.confirmed_open_halt("sh600000", pd.Timestamp("2024-08-06"), False))

    def test_freeze_and_grade_snapshot_digest_enforcement(self):
        with LocalSnapshotStore(self.snap_dir, verify_hashes=True) as store:
            run = Run(self.task, LocalSnapshotSkill(store), self.root / "runs", snapshot_store=store)
            run.defer_grading = True
            run.pin_market()
            run.dispatch("submit_final", {"source": "def weights(s):\n    return {}"}, "freeze-1")
            res = run.finish("completed")
            self.assertEqual(res["data_mode"], "snapshot")
            self.assertEqual(res["snapshot_sha256"], store.snapshot_sha256)
            self.assertTrue((run.report.path / "snapshot-ref.json").is_file())

            graded = grade_run(self.task, run.report.path, self.root / "graded", LocalSnapshotSkill(store), snapshot_store=store)
            self.assertEqual(graded["status"], "scored")

            # Grading without snapshot_store when snapshot-ref.json exists must fail
            with self.assertRaisesRegex(ValueError, "requires local snapshot"):
                grade_run(self.task, run.report.path, self.root / "graded-fail", self.provider, snapshot_store=None)

    def test_v2_keeps_membership_without_fabricating_weights_or_fundamentals(self):
        with LocalSnapshotStore(self.snap_dir) as store:
            members = store.universe_members("custom", date(2024, 7, 15))
            self.assertEqual(sorted(members["symbol"].tolist()), sorted(self.task.universe))
            self.assertTrue(members.weight.isna().all())
            with self.assertRaises(DataUnavailable):
                store.fundamentals_as_of(["sh600000"], pd.date_range("2024-07-10", periods=2))
            with self.assertRaises(DataUnavailable):
                store.query_bars("sh600000", "2024-07-10", "2024-07-11", ["outstanding_share"])

    def test_incremental_update_detects_historical_mutation(self):
        # Clean update succeeds
        v2_ok = self.root / "snap-v2-ok"
        upd = update_snapshot(
            base_dir=self.snap_dir,
            output_dir=v2_ok,
            new_end_date=date(2025, 2, 28),
            provider=self.provider,
            workers=2,
            on_reconcile_error="raise",
        )
        self.assertGreater(upd["historical_immutability_checked_rows"], 100)

        # Mutated upstream historical close raises DataConflict
        v2_bad = self.root / "snap-v2-bad"
        mutated = SyntheticMarketProvider(mutate_close_on="2024-05-15")
        with self.assertRaisesRegex(DataConflict, "historical mutation"):
            update_snapshot(
                base_dir=self.snap_dir,
                output_dir=v2_bad,
                new_end_date=date(2025, 2, 28),
                provider=mutated,
                workers=2,
                on_reconcile_error="raise",
            )


if __name__ == "__main__":
    unittest.main()


class DataQualityFixesTests(unittest.TestCase):
    def test_a_share_limit_ratio_covers_all_boards_reforms_and_st(self):
        from quant_bench.data.builder.market import _a_share_limit_ratio

        # STAR + CDR always 20% even if ST
        self.assertEqual(_a_share_limit_ratio("sh688001", date(2020, 1, 2), is_st=False), 0.20)
        self.assertEqual(_a_share_limit_ratio("sh689009", date(2024, 4, 25), is_st=False), 0.20)
        self.assertEqual(_a_share_limit_ratio("sh688001", date(2024, 4, 25), is_st=True), 0.20)
        # ChiNext sz300/301/302: 10% before 2020-08-24, 20% from 2020-08-24 onward
        self.assertEqual(_a_share_limit_ratio("sz300001", date(2020, 8, 21), is_st=False), 0.10)
        self.assertEqual(_a_share_limit_ratio("sz300001", date(2020, 8, 24), is_st=False), 0.20)
        self.assertEqual(_a_share_limit_ratio("sz302132", date(2025, 3, 10), is_st=False), 0.20)
        self.assertEqual(_a_share_limit_ratio("sz301001", date(2025, 3, 10), is_st=True), 0.20)
        # Main Board ST: 5% before 2026-07-06, 10% from 2026-07-06 onward
        self.assertEqual(_a_share_limit_ratio("sh600221", date(2021, 12, 6), is_st=True), 0.05)
        self.assertEqual(_a_share_limit_ratio("sh600053", date(2026, 7, 3), is_st=True), 0.05)
        self.assertEqual(_a_share_limit_ratio("sh600053", date(2026, 7, 6), is_st=True), 0.10)
        # Main Board delisting consolidation days after day 1 use 10% even when marked ST
        self.assertEqual(_a_share_limit_ratio("sh600291", date(2022, 5, 18), is_st=True), 0.10)
        # BSE 30%
        self.assertEqual(_a_share_limit_ratio("bj430047", date(2024, 1, 2), is_st=False), 0.30)

    def test_ninebot_stores_baostock_quotes_and_multiplier(self):
        symbol = "sh689009"
        dates = pd.bdate_range("2024-07-01", "2024-07-05", name="date")
        fields = ["open", "high", "low", "close"]
        provider = SyntheticMarketProvider()
        fetch = provider.fetch

        def raw_only(name, params):
            if name == BARS:
                self.assertEqual(params["adjust"], "")
            return fetch(name, params)

        provider.fetch = raw_only
        factor = 1.007044
        def adjusted(sym, start, end):
            rows = fetch(BARS, {"symbol":sym, "adjust":"", "start_date":start.strftime("%Y%m%d"),
                               "end_date":end.strftime("%Y%m%d")})
            return [{**r, **{c: r[c] * factor + .0001 for c in fields}} for r in rows]

        with tempfile.TemporaryDirectory() as tmp, patch("quant_bench.data.builder.baostock_client.BaoStockClient") as cls:
            client = cls.return_value.__enter__.return_value
            client.fetch_hfq_bars.side_effect = adjusted
            client.fetch_hfq_factors.return_value = [{"date":"2020-10-29","hfq_factor":factor}]
            root = Path(tmp) / "fixture"
            build_snapshot(output_dir=root, universe_spec=symbol, start_date=dates[0].date(),
                           end_date=dates[-1].date(), provider=provider)
            stored = pd.read_parquet(root / "market" / "market_daily.parquet").sort_values("date")
            np.testing.assert_array_equal(pd.to_datetime(stored.date), dates)
            for field in fields:
                np.testing.assert_allclose(stored[f"hfq_{field}"], stored[f"raw_{field}"] * factor + .0001, atol=1e-10)
            np.testing.assert_allclose(stored.hfq_factor, factor)
            with LocalSnapshotStore(root) as store:
                for price, multiplier in (("hfq", factor), ("raw", 1.0)):
                    bars = store.query_bars(symbol, dates[0], dates[-1], ["vwap"], research_price=price)
                    np.testing.assert_allclose(bars.vwap, stored.amount / stored.volume * multiplier)
                self.assertEqual(store.manifest.provenance["hfq_source_overrides"][symbol], BAOSTOCK_HFQ)

    def test_ninebot_differential_dividend_keeps_exchange_reference(self):
        from decimal import Decimal
        from quant_bench.data.corporate_actions import Distribution, reconcile
        dates = pd.to_datetime(["2025-06-12", "2025-06-13"])
        raw = pd.DataFrame({"open": [60., 59.], "high": 61., "low": 58.,
                            "close": [60.55, 58.50], "volume": 100.}, index=dates)
        factors = pd.Series([1.007044, 1.026022], index=dates)
        adj = raw.mul(factors, axis=0)
        events = {dates[1]: [Distribution(dates[0], Decimal("1.131"), Decimal(0))]}
        _, execution = reconcile("sh689009", dates, raw, adj, factors, events, True)
        self.assertEqual(execution.at[dates[1], "reference"], 59.43)

    def test_ninebot_rejects_missing_upstream_hfq_prices(self):
        from quant_bench.data.corporate_actions import adjusted_prices

        dates = pd.bdate_range("2025-06-12", periods=2)
        raw = pd.DataFrame({"open": 59., "high": 60., "low": 58., "close": 59., "volume": 100.}, index=dates)
        for quotes in (raw.iloc[:1], raw.assign(high=np.nan)):
            with self.assertRaises(DataConflict):
                adjusted_prices("sh689009", raw, quotes, None, False)

    def test_price_limit_invariant_rejects_breached_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = SyntheticMarketProvider()
            # Inject an impossible 25% spike on a normal Main Board day
            orig_fetch = provider.fetch
            def bad_fetch(name, params):
                rows = orig_fetch(name, params)
                if name == "stock_zh_a_hist_sina" and params.get("adjust") == "":
                    rows = [dict(r) for r in rows]
                    rows[-1]["high"] = round(float(rows[-2]["close"]) * 1.25, 2)
                return rows
            provider.fetch = bad_fetch
            with self.assertRaisesRegex(DataConflict, "price-limit build-time invariant failed"):
                build_snapshot(
                    output_dir=Path(tmp) / "snap-bad-limit",
                    universe_spec="sh600000",
                    start_date="2024-01-02",
                    end_date="2024-01-15",
                    provider=provider,
                    workers=1,
                    fetch_suspensions=False,
                    use_baostock=False,
                    enforce_price_limit_invariant=True,
                )

    def test_restructuring_holder_shares_roundtrip_via_snapshot_store(self):
        from decimal import Decimal
        import pyarrow as pa
        from quant_bench.data.snapshot.schema import CORPORATE_ACTIONS_SCHEMA, atomic_write_parquet

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snap-ca"
            provider = SyntheticMarketProvider()
            build_snapshot(
                output_dir=snap_dir,
                universe_spec="sh600221",
                start_date="2024-01-02",
                end_date="2024-01-15",
                provider=provider,
                workers=1,
                fetch_suspensions=False,
                use_baostock=False,
            )
            # Write a restructuring row into corporate_actions and verify LocalSnapshotStore loads holder_shares=0
            ca_df = pd.DataFrame([{
                "market": "cn",
                "symbol": "sh600221",
                "ex_date": date(2024, 1, 8),
                "record_date": date(2024, 1, 5),
                "ann_date": date(2024, 1, 3),
                "report_period": "2023三季报",
                "dividend_type": "重整转增",
                "cash_per_share": "0",
                "shares_per_share": "1.0",
                "bonus_per_10": "0",
                "transfer_per_10": "10.0",
                "cash_per_10": "0",
                "holder_shares_per_share": "0",
                "is_restructuring": True,
                "allocation_basis": "none_to_existing_holders",
            }])
            atomic_write_parquet(
                snap_dir / "market" / "corporate_actions.parquet",
                pa.Table.from_pylist(ca_df.to_dict("records"), schema=CORPORATE_ACTIONS_SCHEMA),
            )
            store = LocalSnapshotStore(snap_dir, verify_hashes=False)
            try:
                store._ensure_corporate_actions()
                evts = store._corp_actions_by_symbol[("cn", "sh600221")][pd.Timestamp("2024-01-08")]
                self.assertEqual(len(evts), 1)
                self.assertEqual(evts[0].shares, Decimal("1.0"))
                self.assertEqual(evts[0].holder_shares, Decimal("0"))
                self.assertEqual(evts[0].effective_shares, Decimal("0"))
            finally:
                store.close()
