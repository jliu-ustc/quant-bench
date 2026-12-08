import asyncio
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT

from quant_bench.contracts import DataUnavailable
from quant_bench.data.akshare_skill import MarketDataPool


# Real stdio disconnects exercise the installed MCP client's EOF handling and process cleanup.
SERVER = """
import json, os, sys
from pathlib import Path
root = Path(__file__).parent
pid = os.getpid()
(root / f"{pid}.pid").touch()
for raw in sys.stdin:
    request = json.loads(raw)
    if "id" not in request:
        continue
    if request["method"] == "initialize":
        result = {"protocolVersion": request["params"]["protocolVersion"],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fixture", "version": "1"}}
    elif request["method"] == "tools/list":
        result = {"tools": [{"name": "get_data", "inputSchema": {"type": "object"}}]}
    else:
        args = request["params"]["arguments"]
        offset, name = args["offset"], args["name"]
        with (root / "calls").open("a") as log:
            print(pid, name, offset, file=log)
        if name == "always_closed" or (name == "split" and offset == 1 and not (root / "restarted").exists()):
            (root / "restarted").touch()
            os._exit(17)
        if name == "invalid":
            result = {"isError": True, "content": [{"type": "text", "text": "invalid input"}]}
        else:
            page = {"offset": offset, "rows": [pid], "total_rows": 2 if name == "split" else 1}
            result = {"content": [{"type": "text", "text": json.dumps(page)}]}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"""


class MarketPoolTests(unittest.TestCase):
    def test_ninebot_routes_only_adjusted_requests_to_baostock(self):
        from datetime import date
        from quant_bench.data.akshare_skill import OnlineSkill
        from quant_bench.data.policy import BARS
        for skill in (OnlineSkill(), MarketDataPool()):
            with patch("quant_bench.data.builder.baostock_client.BaoStockClient") as cls, patch.object(skill, "_fetch_aktools") as ak:
                client = cls.return_value.__enter__.return_value
                params = dict(symbol="sh689009", start_date="20250612", end_date="20250613")
                skill.fetch(BARS, dict(params, adjust="hfq"))
                client.fetch_hfq_bars.assert_called_once_with("sh689009", date(2025, 6, 12), date(2025, 6, 13))
                skill.fetch(BARS, dict(params, adjust="hfq-factor"))
                client.fetch_hfq_factors.assert_called_once()
                ak.assert_not_called()
                skill.fetch(BARS, dict(params, adjust=""))
                skill.fetch(BARS, dict(params, symbol="sh603688", adjust="hfq"))
                self.assertEqual(ak.call_count, 2)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = self.root / "server"
        script.write_text("#!" + sys.executable + "\n" + SERVER)
        script.chmod(0o700)
        self.enterContext(patch.dict(os.environ, AKTOOLS_MCP=str(script)))

    def pids(self):
        return {int(p.stem) for p in self.root.glob("*.pid")}

    def calls(self, name):
        rows = [line.split() for line in (self.root / "calls").read_text().splitlines()]
        return [(int(pid), int(offset)) for pid, interface, offset in rows if interface == name]

    def assert_reaped(self):
        for pid in self.pids():
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_two_reused_children_per_run_and_cleanup_on_exception(self):
        for run in range(2):
            before = self.pids()
            with self.assertRaisesRegex(RuntimeError, "run stopped"), MarketDataPool() as market:
                with ThreadPoolExecutor(8) as executor:
                    rows = list(executor.map(lambda _: market.fetch("bars", {}), range(24)))
                started = self.pids() - before
                self.assertEqual(len(started), 2)
                self.assertEqual({row[0] for row in rows}, started)
                raise RuntimeError("run stopped")
            self.assert_reaped()

    def test_disconnect_discards_partial_pages_and_restarts_only_failed_child(self):
        with MarketDataPool() as market:
            rows = market.fetch("split", {})
            self.assertEqual(rows[0], rows[1])
            calls = self.calls("split")
            self.assertEqual([offset for _, offset in calls], [0, 1, 0, 1])
            self.assertNotEqual(calls[0][0], calls[-1][0])
            self.assertEqual(len(self.pids()), 3)
        self.assert_reaped()

    def test_retry_limit_and_application_errors(self):
        with MarketDataPool() as market:
            with self.assertRaises(DataUnavailable):
                market.fetch("invalid", {})
            with self.assertRaises(DataUnavailable):
                market.fetch("always_closed", {})
            self.assertEqual(len(self.calls("invalid")), 1)
            self.assertEqual(len(self.calls("always_closed")), 3)
            self.assertTrue(market.fetch("bars", {}))
        self.assert_reaped()

    def test_timeout_retries_on_a_new_session(self):
        clients = []

        async def read(client, name, params):
            clients.append(client)
            if len(clients) == 1:
                raise error
            return ["ok"]

        for error in (TimeoutError(), MCPError(REQUEST_TIMEOUT, "read timed out")):
            clients.clear()
            with self.subTest(error=error), MarketDataPool() as market, patch.object(market, "_read_pages", side_effect=read):
                self.assertEqual(market.fetch("bars", {}), ["ok"])
            self.assertIsNot(clients[0], clients[1])
            self.assert_reaped()

    def test_concurrent_disconnect_replaces_one_generation(self):
        live, opened = set(), []
        both_readers = asyncio.Event()
        failed_requests = []

        @asynccontextmanager
        async def connection():
            client = object()
            opened.append(client)
            live.add(client)
            self.assertLessEqual(len(live), 2)
            try:
                yield client
            finally:
                live.remove(client)

        async def read(client, name, params):
            if client is opened[0]:
                failed_requests.append(name)
                if len(failed_requests) == 2:
                    both_readers.set()
                await asyncio.wait_for(both_readers.wait(), 5)
                raise MCPError(CONNECTION_CLOSED, "closed")
            await asyncio.sleep(.04)
            return [name]

        with patch("quant_bench.data.akshare_skill.market_client", connection), MarketDataPool(concurrency=4) as market:
            with patch.object(market, "_read_pages", side_effect=read), ThreadPoolExecutor(4) as executor:
                rows = list(executor.map(lambda i: market.fetch(str(i), {}), range(4)))
            self.assertEqual(rows, [[str(i)] for i in range(4)])
            self.assertEqual(len(opened), 3)
        self.assertFalse(live)

    def test_configured_limit_applies_to_overlapping_reads(self):
        active = peak = 0

        async def read(client, name, params):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if active == limit:
                at_capacity.set()
            await asyncio.wait_for(at_capacity.wait(), 5)
            active -= 1
            return []

        for limit in (1, 4, 8):
            at_capacity = asyncio.Event()
            peak = 0
            with self.subTest(limit=limit), MarketDataPool(concurrency=limit) as market:
                with patch.object(market, "_read_pages", side_effect=read), ThreadPoolExecutor(12) as executor:
                    list(executor.map(lambda _: market.fetch("bars", {}), range(20)))
                self.assertEqual(peak, limit)
            self.assert_reaped()
