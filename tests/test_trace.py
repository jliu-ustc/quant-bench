import json
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_benchmark import TestSkill, sample
from quant_bench.agent.dataelf import read_pi_log
from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.report import fingerprint
from quant_bench.runner import Run


class CallTraceTests(unittest.TestCase):
    def test_market_columns_schema(self):
        from mcp.server.mcpserver import MCPServer
        from quant_bench.research.gateway.mcp_server import serve

        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"), TestSkill(), root)
            async def inspect_tools(server):
                tool = next(t for t in await server.list_tools() if t.name == "get_market_bars")
                schema = tool.model_dump(by_alias=True)["inputSchema"]["properties"]["columns"]
                self.assertEqual(schema["anyOf"][0]["items"]["type"], "string")
                self.assertIn("YYYY-MM-DD", tool.description)
                self.assertIn("next_offset", tool.description)
            with patch.object(MCPServer, "run_stdio_async", inspect_tools):
                serve(run)

    def test_agent_transport_errors(self):
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"), TestSkill(), root)
            from quant_bench.research.gateway.mcp_server import build_server
            from mcp import Client

            async def requests():
                server = build_server(run)
                async with Client(server) as client:
                    for name, args in [("unknown", {}), ("get_market_bars", {"columns": []}),
                                       ("get_trading_calendar", {"start":"2023-01-03", "end":"2023-01-04"})]:
                        result = await client.call_tool(name, args)
                        self.assertEqual(result.is_error, name != "get_trading_calendar")
            asyncio.run(requests())
            events = [json.loads(line) for line in (run.report.path / "events.jsonl").read_text().splitlines()]
            self.assertEqual([e["status"] for e in events if e["event"] == "tool_result"], ["ok"])

    def test_pi_compaction_outcome_and_retry(self):
        events = [
            {"type": "compaction_start", "reason": "threshold"},
            {"type": "compaction_end", "reason": "threshold", "result": {"summary": "private-text"}, "willRetry": False},
            {"type": "compaction_end", "reason": "overflow", "errorMessage": "private-text", "willRetry": False},
            {"type": "compaction_end", "reason": "overflow", "result": {}, "willRetry": True},
        ]
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"), TestSkill(), root)
            log = Path(root) / "pi_events.jsonl"
            log.write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(read_pi_log(log, run.report), [])
            raw = (run.report.path / "events.jsonl").read_text()
            self.assertNotIn("private-text", raw)
            recorded = [e for e in map(json.loads, raw.splitlines()) if e["event"].startswith("pi_compaction")]
            self.assertEqual([e["reason"] for e in recorded], ["threshold", "threshold", "overflow", "overflow"])
            self.assertEqual([(e["completed"], e["will_retry"]) for e in recorded[1:]],
                             [(True, False), (False, False), (True, True)])

    def test_pi_validation_failure_before_dispatch(self):
        args = {"column": "private-value"}
        identity = {"toolCallId": "pi-call", "toolName": "aggregate_result"}
        events = [
            dict(identity, type="tool_execution_start", args=args),
            dict(identity, type="tool_execution_end", isError=True, result={"content": [
                {"type": "text", "text": 'Validation failed for tool "aggregate_result": private-value'}]}),
            {"type": "message_end", "message": {"role": "assistant", "usage": {"totalTokens": 30}}},
        ]
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"), TestSkill(), root)
            log = Path(root) / "pi_events.jsonl"
            log.write_text("\n".join(map(json.dumps, events)))
            self.assertEqual(read_pi_log(log, run.report), [30])
            raw = (run.report.path / "events.jsonl").read_text()
            error = json.loads(raw.splitlines()[-1])
            self.assertEqual(error["event"], "pi_tool_error")
            self.assertEqual(error["reason"], "invalid tool arguments")
            self.assertEqual(error["query_hash"], fingerprint(["aggregate_result", args]))
            self.assertNotIn("private-value", raw)

    def test_failure_retry_and_replay(self):
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"), TestSkill(), root)
            args = {"symbol": run.task.universe[0], "columns": ["close"],
                    "start":"2023-01-01", "end":"2023-01-10"}
            with patch.object(run.session.skill, "fetch", side_effect=DataUnavailable("sensitive-upstream-body")):
                with self.assertRaises(DataUnavailable):
                    run.dispatch("get_market_bars", args, "first")
            result = run.dispatch("get_market_bars", args, "next")
            self.assertEqual(result, run.dispatch("get_market_bars", args, "next"))
            with self.assertRaises(CandidateError):
                run.dispatch("get_market_bars", dict(args, end="2023-02-01"), "next")
            with self.assertRaises(ValueError):
                run.dispatch("get_market_bars", dict(args, end="private-invalid-date"), "third")
            raw = (run.report.path/"events.jsonl").read_text()
            events = list(map(json.loads, raw.splitlines()))
            calls = [e for e in events if e["event"] == "tool_call"]
            results = [e for e in events if e["event"] == "tool_result"]
            self.assertEqual([e["call"] for e in calls], [e["call"] for e in results])
            self.assertEqual([e["previous_same_query"] for e in calls], [None,1,2,None,None])
            self.assertEqual([e["replay"] for e in results], [False,False,True,False,False])
            self.assertEqual([e["status"] for e in results],
                             ["data_unavailable","ok","ok","request_error","request_error"])
            self.assertEqual(results[-1]["reason"], "invalid ISO date")
            self.assertEqual(sum(e["event"]=="source_error" for e in events),1)
            self.assertNotIn("private-invalid-date", raw)
            self.assertNotIn("sensitive-upstream-body", raw)
