import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from quant_bench.contracts import DataConflict, DataUnavailable
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.data.snapshot.schema import (
    CALENDAR_SCHEMA,
    MARKET_DAILY_SCHEMA,
    STOCK_META_PIT_SCHEMA,
    SUSPENSIONS_SCHEMA,
    UNIVERSE_MEMBERSHIP_SCHEMA,
    FileEntry,
    SnapshotManifest,
    atomic_write_json,
    atomic_write_parquet,
    compute_snapshot_sha256,
)
from quant_bench.research.gateway import (
    AuditRejection,
    GatewayConfig,
    ResearchGateway,
    build_research_mcp_server,
    infer_symbol_market,
)


LIVE_V2_SNAPSHOT = os.environ.get("QUANT_BENCH_TEST_CN_SNAPSHOT")


class FakeMarketAdapter:
    def __init__(self, bars_by_key=None, cal_by_market=None):
        self.bars_by_key = bars_by_key or {}
        self.cal_by_market = cal_by_market or {}
        self.bar_calls = []
        self.cal_calls = []

    def fetch_bars(self, market, symbol, start, end, price_mode, timeout):
        self.bar_calls.append((market, symbol, start.isoformat(), end.isoformat(), price_mode))
        handler = self.bars_by_key.get((market, symbol))
        if callable(handler):
            return handler(start, end, price_mode)
        if handler is None:
            return [], "ok"
        return handler, "ok"

    def fetch_calendar(self, market, start, end, timeout):
        self.cal_calls.append((market, start.isoformat(), end.isoformat()))
        days = self.cal_by_market.get(market, [])
        return days, "ok"


def _build_mini_v2_snapshot(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "market").mkdir(exist_ok=True)

    cal_tbl = pa.table(
        {
            "market": ["cn", "cn", "cn", "cn", "cn"],
            "trade_date": [
                date(2024, 6, 26),
                date(2024, 6, 27),
                date(2024, 6, 28),
                date(2024, 7, 1),
                date(2024, 7, 2),
            ],
        },
        schema=CALENDAR_SCHEMA,
    )
    pq.write_table(cal_tbl, root / "market/calendar.parquet")

    daily_tbl = pa.table(
        {
            "market": ["cn"] * 5,
            "symbol": ["sh600000"] * 5,
            "date": [
                date(2024, 6, 26),
                date(2024, 6, 27),
                date(2024, 6, 28),
                date(2024, 7, 1),  # Post-cutoff row inside snapshot
                date(2024, 7, 2),
            ],
            "raw_open": [10.0, 10.2, 10.5, 11.0, 11.2],
            "raw_high": [10.3, 10.6, 10.8, 11.4, 11.5],
            "raw_low": [9.9, 10.1, 10.4, 10.9, 11.0],
            "raw_close": [10.2, 10.5, 10.7, 11.2, 11.3],
            "volume": [1000.0, 1200.0, 1500.0, 2000.0, 1800.0],
            "amount": [10200.0, 12600.0, 16050.0, 22400.0, 20340.0],
            "hfq_open": [20.0, 20.4, 21.0, 22.0, 22.4],
            "hfq_high": [20.6, 21.2, 21.6, 22.8, 23.0],
            "hfq_low": [19.8, 20.2, 20.8, 21.8, 22.0],
            "hfq_close": [20.4, 21.0, 21.4, 22.4, 22.6],
            "hfq_factor": [2.0, 2.0, 2.0, 2.0, 2.0],
            "limit_up": [11.0, 11.22, 11.55, 11.77, 12.32],
            "limit_down": [9.0, 9.18, 9.45, 9.63, 10.08],
            "no_price_limit": [False] * 5,
            "suspended": [False] * 5,
            "source_row_missing": [False] * 5,
        },
        schema=MARKET_DAILY_SCHEMA,
    )
    pq.write_table(daily_tbl, root / "market/market_daily.parquet")

    susp_tbl = pa.table(
        {"market": [], "symbol": [], "start_date": [], "end_date": [], "term": [], "reason": [], "source": []},
        schema=SUSPENSIONS_SCHEMA,
    )
    pq.write_table(susp_tbl, root / "market/suspensions.parquet")

    univ_tbl = pa.table(
        {
            "universe": ["csi300", "csi300", "csi300"],
            "market": ["cn", "cn", "cn"],
            "symbol": ["sh600000", "sh600001", "sh600999"],
            "start_date": [date(2020, 1, 1), date(2020, 1, 1), date(2024, 8, 1)],
            "end_date": [date(2026, 12, 31), date(2024, 9, 15), date(2026, 12, 31)],
        },
        schema=UNIVERSE_MEMBERSHIP_SCHEMA,
    )
    pq.write_table(univ_tbl, root / "market/universe_membership.parquet")

    meta_tbl = pa.table(
        {
            "market": ["cn", "cn", "cn"],
            "symbol": ["sh600000", "sh600001", "sh600999"],
            "available_at": [
                "2020-01-01T00:00:00+08:00",
                "2020-01-01T00:00:00+08:00",
                "2024-06-01T00:00:00+08:00",  # Even if row exists early, list_date is in future!
            ],
            "effective_date": [date(2020, 1, 1), date(2020, 1, 1), date(2024, 6, 1)],
            "exchange": ["SSE", "SSE", "SSE"],
            "list_date": [date(1999, 11, 10), date(2001, 5, 1), date(2024, 8, 1)],
            "delist_date": [None, date(2024, 9, 15), None],  # sh600001 delists AFTER 2024-06-30!
            "is_st": [False, True, False],
        },
        schema=STOCK_META_PIT_SCHEMA,
    )
    pq.write_table(meta_tbl, root / "market/stock_meta_pit.parquet")

    files = {
        "market/calendar.parquet": atomic_write_parquet(root / "market/calendar.parquet", cal_tbl),
        "market/market_daily.parquet": atomic_write_parquet(root / "market/market_daily.parquet", daily_tbl),
        "market/suspensions.parquet": atomic_write_parquet(root / "market/suspensions.parquet", susp_tbl),
        "market/universe_membership.parquet": atomic_write_parquet(root / "market/universe_membership.parquet", univ_tbl),
        "market/stock_meta_pit.parquet": atomic_write_parquet(root / "market/stock_meta_pit.parquet", meta_tbl),
    }
    manifest = SnapshotManifest(
        snapshot_id="mini-cn-v2",
        schema_version=2,
        built_at_utc="2026-01-01T00:00:00+00:00",
        coverage={"markets": ["cn"], "symbols_count": 3, "first_date": "2024-06-26", "last_date": "2024-07-02"},
        files=files,
        snapshot_sha256=compute_snapshot_sha256(files),
    )
    atomic_write_json(root / "manifest.json", manifest.model_dump(mode="json"))
    return root


class IndexSnapshotTests(unittest.TestCase):
    def test_membership_union_and_overlapping_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, extra in [("csi300", "sh600001"), ("csi500", "sh600002")]:
                leaf = _build_mini_v2_snapshot(root / index)
                path = leaf / "manifest.json"
                manifest = SnapshotManifest.model_validate_json(path.read_text())
                manifest.coverage.universes = [index]
                files = manifest.files
                for name in ["market_daily", "universe_membership"]:
                    rel = f"market/{name}.parquet"
                    table = pq.read_table(leaf / rel)
                    rows = table.to_pylist()
                    if name == "market_daily":
                        rows += [dict(row, symbol=extra) for row in rows]
                    else:
                        rows = [dict(rows[0], universe=index), dict(rows[1], universe=index, symbol=extra)]
                    files[rel] = atomic_write_parquet(leaf / rel, pa.Table.from_pylist(rows, schema=table.schema))
                manifest.snapshot_sha256 = compute_snapshot_sha256(files)
                atomic_write_json(path, manifest.model_dump(mode="json"))

            with LocalSnapshotStore(root, indices=("csi500", "csi300")) as store:
                dates = store.calendar()
                members = store.membership_panel("csi300+csi500", dates, market="cn")
                self.assertEqual(list(members.columns), ["sh600000", "sh600001", "sh600002"])
                self.assertTrue(members.to_numpy().all())
                table = store.read_market_table("market_daily.parquet", columns=["volume"])
                self.assertEqual(table.num_rows, 3 * len(dates))
            with LocalSnapshotStore(root, indices=("csi300",)) as store:
                self.assertEqual(store.root, root / "csi300")
                self.assertTrue(store.query_bars("sh600002", dates[0], dates[-1], ["close"]).empty)
            with self.assertRaises(DataUnavailable):
                LocalSnapshotStore(root, indices=("csi300", "missing"))

            # Conflicting values for the same security on the same day cannot be counted twice.
            rel = "market/market_daily.parquet"
            table = pq.read_table(leaf / rel)
            rows = table.to_pylist()
            rows[0]["volume"] += 1
            files[rel] = atomic_write_parquet(leaf / rel, pa.Table.from_pylist(rows, schema=table.schema))
            manifest.snapshot_sha256 = compute_snapshot_sha256(files)
            atomic_write_json(path, manifest.model_dump(mode="json"))
            with LocalSnapshotStore(root) as store, self.assertRaises(DataConflict):
                store.read_market_table("market_daily.parquet", columns=["volume"])


class TestMarketGateway(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.snap_dir = _build_mini_v2_snapshot(self.tmp_path / "mini-cn-v2")

    def tearDown(self):
        self.tmp.cleanup()

    def test_symbol_auto_routing_inference(self):
        self.assertEqual(infer_symbol_market("sh600519"), ("sh600519", "cn"))
        self.assertEqual(infer_symbol_market("600519.SH"), ("sh600519", "cn"))
        self.assertEqual(infer_symbol_market("000001.sz"), ("sz000001", "cn"))
        self.assertEqual(infer_symbol_market("AAPL"), ("AAPL", "us"))
        self.assertEqual(infer_symbol_market("brk-b"), ("BRK.B", "us"))
        with self.assertRaises(AuditRejection):
            infer_symbol_market("1234567890!")

    def test_ingress_pit_and_market_routing_rejections(self):
        cfg = GatewayConfig.from_cutoff_date(
            "2024-06-30",
            market="cn",
            allowed_markets=("cn",),
            snapshot_path=self.snap_dir,
            cache_path=self.tmp_path / "cache.sqlite",
            audit_log_path=self.tmp_path / "audit.jsonl",
        )
        adapter = FakeMarketAdapter()
        with ResearchGateway(cfg, market_adapter=adapter) as gw:
            # 1. Forbidden forward-adjusted qfq
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("sh600000", "2024-06-26", "2024-06-28", price_mode="qfq")
            self.assertEqual(cm.exception.code, "REJECT_FORBIDDEN_PRICE_MODE")

            # 2. Future end date (> 2024-06-29)
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("sh600000", "2024-06-26", "2024-07-01")
            self.assertEqual(cm.exception.code, "REJECT_FUTURE_CUTOFF")

            # 3. Auto-routed US symbol rejected in CN-only gateway
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("AAPL", "2024-06-26", "2024-06-28")
            self.assertEqual(cm.exception.code, "REJECT_MARKET_DISABLED")

            # 4. Explicit market mismatch
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("AAPL", "2024-06-26", "2024-06-28", market="cn")
            self.assertEqual(cm.exception.code, "REJECT_MARKET_SYMBOL_MISMATCH")

            # 5. Invalid columns & oversized limit
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("sh600000", "2024-06-26", "2024-06-28", columns=["qfq_close"])
            self.assertEqual(cm.exception.code, "REJECT_INVALID_COLUMNS")
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("sh600000", "2024-06-26", "2024-06-28", limit=999)
            self.assertEqual(cm.exception.code, "REJECT_INVALID_LIMIT")

        self.assertEqual(len(adapter.bar_calls), 0)

    def test_three_tier_cache_through_and_egress_pit_filtering(self):
        # Dual-market gateway: CN has snapshot (sh600000), sh600036 and US AAPL fall through to adapter -> SQLite cache!
        cfg = GatewayConfig.from_cutoff_date(
            "2024-06-30",
            market="cn",
            allowed_markets=("cn", "us"),
            snapshots={"cn": self.snap_dir},
            cache_path=self.tmp_path / "cache.sqlite",
            audit_log_path=self.tmp_path / "audit.jsonl",
        )
        fake_cn_ext = [
            {"date": "2024-06-26", "open": 30.0, "high": 31.0, "low": 29.5, "close": 30.5, "volume": 5000.0, "amount": 152500.0, "suspended": False},
            {"date": "2024-06-27", "open": 30.5, "high": 31.5, "low": 30.0, "close": 0.0, "volume": 100.0, "suspended": False},  # Dirty close=0 row
            {"date": "2024-06-28", "open": 31.0, "high": 32.0, "low": 30.8, "close": 31.8, "volume": 6000.0, "amount": 190800.0, "suspended": False},
            {"date": "2024-07-05", "open": 40.0, "high": 41.0, "low": 39.0, "close": 40.5, "volume": 9000.0, "suspended": False},  # Malicious future bar!
        ]
        fake_us_ext = [
            {"date": "2024-06-26", "open": 211.0, "high": 214.0, "low": 210.0, "close": 213.25, "volume": 50e6, "no_price_limit": True, "suspended": False},
            {"date": "2024-06-27", "open": 214.0, "high": 215.5, "low": 212.0, "close": 214.10, "volume": 48e6, "no_price_limit": True, "suspended": False},
            {"date": "2024-07-01", "open": 220.0, "high": 225.0, "low": 219.0, "close": 224.0, "volume": 60e6, "no_price_limit": True, "suspended": False},  # Future!
        ]
        adapter1 = FakeMarketAdapter(
            bars_by_key={("cn", "sh600036"): fake_cn_ext, ("us", "AAPL"): fake_us_ext},
            cal_by_market={"us": ["2024-06-26", "2024-06-27", "2024-06-28", "2024-07-01"]},
        )
        with ResearchGateway(cfg, market_adapter=adapter1) as gw1:
            # Tier 0 hit: sh600000 in snapshot -> 0 upstream calls, pagination + summary work!
            r_snap = gw1.get_market_bars("sh600000", "2024-06-26", "2024-06-28", price_mode="hfq", limit=2)
            self.assertEqual(r_snap["origin"], "snapshot")
            self.assertEqual(r_snap["total_rows"], 3)
            self.assertEqual(len(r_snap["rows"]), 2)
            self.assertEqual(r_snap["next_offset"], 2)
            self.assertAlmostEqual(r_snap["rows"][0]["close"], 20.4)
            summary = gw1.summarize_market_bars(r_snap["result_id"])
            self.assertEqual(summary["row_count"], 3)
            self.assertAlmostEqual(summary["first_close"], 20.4)
            self.assertAlmostEqual(summary["last_close"], 21.4)
            self.assertEqual(len(adapter1.bar_calls), 0)

            # Tier 2 fallback: sh600036 missing in snapshot -> audited external fetch -> drops future & close=0 rows!
            r_cn_ext = gw1.get_market_bars("sh600036", "2024-06-26", "2024-06-28", price_mode="hfq")
            self.assertEqual(r_cn_ext["origin"], "upstream")
            self.assertEqual([row["date"] for row in r_cn_ext["rows"]], ["2024-06-26", "2024-06-28"])
            self.assertEqual(len(adapter1.bar_calls), 1)

            # Tier 2 fallback with US auto-routing: AAPL -> market='us' -> drops 2024-07-01 future bar!
            r_us = gw1.get_market_bars("AAPL", "2024-06-26", "2024-06-28", price_mode="hfq")
            self.assertEqual(r_us["market"], "us")
            self.assertEqual(r_us["origin"], "upstream")
            self.assertEqual([row["date"] for row in r_us["rows"]], ["2024-06-26", "2024-06-27"])

            # Calendar for US falls through to upstream & cuts off 2024-07-01
            cal_us = gw1.get_trading_calendar("2024-06-26", "2024-06-28", market="us")
            self.assertEqual(cal_us["origin"], "upstream")
            self.assertEqual(cal_us["dates"], ["2024-06-26", "2024-06-27", "2024-06-28"])

        # Fresh gateway instance: sh600036, AAPL, and US calendar all hit Tier 1 SQLite cache (0 upstream calls!)
        adapter2 = FakeMarketAdapter()
        with ResearchGateway(cfg, market_adapter=adapter2) as gw2:
            r_cn_cached = gw2.get_market_bars("sh600036", "2024-06-26", "2024-06-28", price_mode="hfq")
            self.assertEqual(r_cn_cached["origin"], "cache")
            self.assertEqual(len(r_cn_cached["rows"]), 2)
            r_us_cached = gw2.get_market_bars("AAPL", "2024-06-26", "2024-06-28", price_mode="hfq")
            self.assertEqual(r_us_cached["origin"], "cache")
            cal_us_cached = gw2.get_trading_calendar("2024-06-26", "2024-06-28", market="us")
            self.assertEqual(cal_us_cached["origin"], "cache")
            self.assertEqual(len(adapter2.bar_calls), 0)
            self.assertEqual(len(adapter2.cal_calls), 0)

        # Offline-only mode: unseen MSFT never invokes upstream!
        cfg_off = GatewayConfig.from_cutoff_date(
            "2024-06-30",
            market="cn",
            allowed_markets=("cn", "us"),
            snapshots={"cn": self.snap_dir},
            cache_path=self.tmp_path / "cache.sqlite",
            cache_mode="offline_only",
        )
        adapter3 = FakeMarketAdapter(bars_by_key={("us", "MSFT"): fake_us_ext})
        with ResearchGateway(cfg_off, market_adapter=adapter3) as gw3:
            r_miss = gw3.get_market_bars("MSFT", "2024-06-26", "2024-06-28")
            self.assertEqual(r_miss["origin"], "offline_miss")
            self.assertEqual(r_miss["rows"], [])
            self.assertEqual(len(adapter3.bar_calls), 0)

    def test_universe_and_metadata_pit_redaction(self):
        cfg = GatewayConfig.from_cutoff_date(
            "2024-06-30",
            market="cn",
            allowed_markets=("cn", "us"),
            snapshots={"cn": self.snap_dir},
        )
        with ResearchGateway(cfg, market_adapter=FakeMarketAdapter()) as gw:
            # CSI300 as of 2024-06-30 (cutoff 2024-06-29): sh600999 (added 2024-08-01) NOT visible!
            u = gw.get_universe_members("csi300")
            self.assertEqual(u["symbols"], ["sh600000", "sh600001"])

            # Symbol metadata: sh600999 (future IPO) dropped; sh600001 (future delist 2024-09-15) redacted to None!
            m = gw.get_symbol_meta(["sh600000", "sh600001", "sh600999"])
            self.assertEqual(set(m["metadata"].keys()), {"sh600000", "sh600001"})
            self.assertIsNone(m["metadata"]["sh600001"]["delist_date"])
            self.assertTrue(m["metadata"]["sh600001"]["is_st"])

            # Unmounted US snapshot for PIT universe raises DataUnavailable (never fabricates live list)
            with self.assertRaises(DataUnavailable):
                gw.get_universe_members("sp500")

    def test_mcp_market_tools_end_to_end(self):
        cfg = GatewayConfig.from_cutoff_date(
            "2024-06-30",
            market="cn",
            allowed_markets=("cn", "us"),
            snapshots={"cn": self.snap_dir},
            cache_path=self.tmp_path / "cache.sqlite",
        )

        async def _run():
            with ResearchGateway(cfg, market_adapter=FakeMarketAdapter()) as gw:
                server = build_research_mcp_server(gw)
                def _decode(res):
                    if isinstance(res, tuple):
                        return res[1]
                    self.assertFalse(getattr(res, "is_error", False), msg=res)
                    return res.structured_content if getattr(res, "structured_content", None) is not None else json.loads(res.content[0].text)

                bars = _decode(await server.call_tool("get_market_bars", {"symbol": "sh600000", "start": "2024-06-26", "end": "2024-06-28"}))
                self.assertEqual(bars["origin"], "snapshot")
                self.assertEqual(bars["total_rows"], 3)

                summ = _decode(await server.call_tool("summarize_market_bars", {"result_id": bars["result_id"]}))
                self.assertEqual(summ["row_count"], 3)

                univ = _decode(await server.call_tool("get_universe_members", {"universe": "csi300"}))
                self.assertEqual(univ["symbols"], ["sh600000", "sh600001"])

                # Rejections surface cleanly as MCP is_error=True
                bad_qfq = await server.call_tool("get_market_bars", {"symbol": "sh600000", "start": "2024-06-26", "end": "2024-06-28", "price_mode": "qfq"})
                self.assertTrue(getattr(bad_qfq, "is_error", False))
                self.assertIn("REJECT_FORBIDDEN_PRICE_MODE", bad_qfq.content[0].text)

                bad_fut = await server.call_tool("get_market_bars", {"symbol": "sh600000", "start": "2024-06-26", "end": "2024-07-02"})
                self.assertTrue(getattr(bad_fut, "is_error", False))
                self.assertIn("REJECT_FUTURE_CUTOFF", bad_fut.content[0].text)

        asyncio.run(_run())

    @unittest.skipUnless(LIVE_V2_SNAPSHOT, "set QUANT_BENCH_TEST_CN_SNAPSHOT to enable the live snapshot test")
    def test_live_v2_cn_full_readonly_smoke(self):
        cfg = GatewayConfig.from_cutoff_date(
            "2024-06-30",
            market="cn",
            snapshot_path=Path(LIVE_V2_SNAPSHOT),
            verify_snapshot_hashes=False,
            cache_mode="offline_only",
        )
        with ResearchGateway(cfg) as gw:
            u = gw.get_universe_members("csi300")
            self.assertEqual(u["count"], 300)
            self.assertIn("sh600519", u["symbols"])

            cal = gw.get_trading_calendar("2024-06-01", "2024-06-28")
            self.assertGreaterEqual(cal["count"], 18)
            self.assertEqual(cal["dates"][-1], "2024-06-28")

            bars = gw.get_market_bars("sh600519", "2024-06-01", "2024-06-28", price_mode="hfq")
            self.assertEqual(bars["origin"], "snapshot")
            self.assertEqual(bars["total_rows"], cal["count"])
            summ = gw.summarize_market_bars(bars["result_id"])
            self.assertGreater(summ["first_close"], 0)

            meta = gw.get_symbol_meta(["sh600519"])
            self.assertIn("sh600519", meta["metadata"])
            self.assertFalse(meta["metadata"]["sh600519"]["is_st"])

            # Future query against real v2.0-cn-full (which has data through 2026-11-30) MUST be blocked!
            with self.assertRaises(AuditRejection) as cm:
                gw.get_market_bars("sh600519", "2024-06-01", "2024-07-05")
            self.assertEqual(cm.exception.code, "REJECT_FUTURE_CUTOFF")


if __name__ == "__main__":
    unittest.main()

class MarketCacheConflictTest(unittest.TestCase):
    def test_complete_request_is_immutable(self):
        import tempfile
        from pathlib import Path
        from quant_bench.contracts import DataConflict
        from quant_bench.research.gateway.cache import GatewayCache
        with tempfile.TemporaryDirectory() as tmp:
            cache = GatewayCache(Path(tmp)/"cache.sqlite")
            self.addCleanup(cache.close)
            args = dict(kind="bars", market="us", symbol="A", params={"date":"2024-01-02"},
                        cutoff_date="2024-01-02")
            cache.put_market(**args, status="partial", rows=[])
            cache.put_market(**args, status="ok", rows=[{"close":20}])
            cache.put_market(**args, status="partial", rows=[])
            with self.assertRaises(DataConflict):
                cache.put_market(**args, status="ok", rows=[{"close":21}])
            self.assertEqual(cache.get_market("bars","us","A",args["params"]), ([{"close":20}], "ok"))
