import asyncio
from contextlib import closing
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock

import pandas as pd

from quant_bench.data.snapshot.financials import SCHEMA, load_cn, report
from quant_bench.contracts import TASK_KINDS, Task
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.research.gateway import GatewayConfig, ResearchGateway
from quant_bench.research.gateway.config import AuditRejection
from quant_bench.research.gateway.mcp_server import build_server
from quant_bench.runner import Run
from test_benchmark import ROOT, TestSkill


class FinancialStatementTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / "published.sqlite"
        cn = self.root / "staging.sqlite"
        with closing(sqlite3.connect(cn)) as source:
            source.execute("CREATE TABLE statements(symbol,statement,report_period,disclosed,payload)")
            for day, value in [("20241025", 10), ("20241201", 15), (None, 99)]:
                source.execute("INSERT INTO statements VALUES (?,?,?,?,?)", (
                    "600000.SH", "income", "20240930", day, json.dumps({"ann_date": day, "basic_eps": value, "update_flag": "0"})))
            source.commit()
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript(SCHEMA)
            db.execute("PRAGMA user_version=1")
            load_cn(db, cn)
            db.executemany("INSERT INTO symbols VALUES ('us','FOX',?,?,?)",
                           [("111", "0001-01-01", "2019-03-18"), ("222", "2019-03-19", "9999-12-31")])
            report(db, "us", "111", "2018-12-31", "2019-03-01", "income", {}, [{"value": 100}])
            report(db, "us", "222", "2018-12-31", "2019-03-01", "document", {"source": "issuer_pdf"}, [])
            db.commit()
        self.config = GatewayConfig.from_cutoff_date("2025-03-31", allowed_sources=("financial_statements",),
                         market="cn", financials_path=self.path, universe={"sh600000"}, enable_market_tools=False)

    def test_authorized_financials_without_database(self):
        with ResearchGateway(replace(self.config, financials_path=None)) as gateway:
            self.assertNotIn("get_financial_statements", gateway.tools())

    def test_publication_revisions_scope_and_pages(self):
        with ResearchGateway(self.config) as gateway:
            get = gateway.get_financial_statements
            self.assertEqual(get("600000.SH", "2024-10-25")["reports"], [])
            old = get("600000.SH", "2024-12-01")
            self.assertNotIn("update_flag", old["reports"][0])
            self.assertEqual([(row["value"], row["unit"]) for row in old["items"]], [(10, "CNY/share")])
            new = get("sh600000", "2024-12-02", limit=1)
            self.assertEqual((new["items"][0]["value"], new["next_offset"]), (15, 1))
            self.assertEqual(get("sh600000", "2024-12-02", offset=1)["items"][0]["value"], 10)
            for args in [("sz000001",), ("FOX",), ("sh600000", "2025-04-01")]:
                with self.assertRaises(AuditRejection):
                    get(*args)
        cfg = replace(self.config, members_by_day={date(2024, 12, 2): frozenset()})
        with ResearchGateway(cfg) as gateway, self.assertRaises(AuditRejection):
            gateway.get_financial_statements("sh600000", "2024-12-02")
        with ResearchGateway(replace(self.config, market="us", universe=None)) as gateway:
            self.assertEqual(gateway.get_financial_statements("FOX", "2019-03-18")["items"][0]["value"], 100)
            doc = gateway.get_financial_statements("FOX", "2019-03-19")
            self.assertEqual((doc["items"], doc["reports"][0]["source"]), ([], "issuer_pdf"))

    def test_each_task_registers_the_same_optional_mcp_tool(self):
        dates = pd.DatetimeIndex(["2024-12-31"])
        snapshot = Mock(spec=LocalSnapshotStore, snapshot_id="test", snapshot_sha256="test")
        snapshot.calendar.return_value = dates
        snapshot.membership_panel.return_value = pd.DataFrame({"sh600000": [True]}, index=dates)
        for kind in TASK_KINDS:
            tasks = sorted((ROOT / "tasks" / kind).glob("*/task.yaml"))
            self.assertTrue(tasks, kind)
            task = next((t for t in map(Task.load, tasks) if t.market == "cn"), Task.load(tasks[0]))
            symbol = "sh600000" if task.market == "cn" else "FOX"
            snapshot.membership_panel.return_value = pd.DataFrame({symbol: [True]}, index=dates)
            for enabled in (True, False):
                with self.subTest(kind=task.kind, enabled=enabled):
                    sources = ("financial_statements", "arxiv") if enabled else ()
                    config = task.model_dump(exclude={"research_sources"})
                    # This fixture's financial statement belongs to a single stock.
                    if task.fixed_holdings and symbol not in task.universe:
                        config["universe"] = [symbol, *task.universe[1:]]
                    if enabled:
                        config["research_sources"] = sources
                    configured = Task.model_validate(config)
                    run = Run(configured, TestSkill(), self.root, snapshot_store=snapshot, financials_path=self.path)
                    try:
                        names = {t.name for t in asyncio.run(build_server(run).list_tools())}
                        self.assertEqual("get_financial_statements" in names, enabled)
                        self.assertEqual("search_papers" in names, enabled)
                        self.assertNotIn("search_news", names)
                        if enabled:
                            answer = run.dispatch("get_financial_statements", {"symbol": symbol}, "check")
                            if task.market == "cn":
                                self.assertEqual(answer["items"][0]["value"], 15)
                            else:
                                self.assertTrue(answer["reports"])
                    finally:
                        run.close()
