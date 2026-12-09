import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import yaml

from quant_bench.collect.snapshot import build_snapshot, collect_config
from quant_bench.data.snapshot import CorpusWriter, LocalSnapshotStore, materialize_cutoff_view
from quant_bench.data.snapshot.financials import SCHEMA
from test_snapshot_store import SyntheticBaoStockClient


class CollectConfigTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = self.root / "collect.yaml"
        self.cfg = dict(market="cn", universe=["sh600000"], start="2024-05-13", end="2024-05-17",
                        output="data/named-by-user", data={"market": {"path": "quotes"}})

    def run_config(self):
        self.config.write_text(yaml.safe_dump(self.cfg))
        return collect_config(self.config)

    def test_source_or_path_required_before_fetch(self):
        for spec in ({}, {"source": "baostock", "path": "quotes"}, {"source": "tushare"}):
            self.cfg["data"]["market"] = spec
            with self.assertRaises(ValueError):
                self.run_config()
        self.assertFalse((self.root / "data").exists())

    def test_window_documents_and_disclosures_survive_relocation_and_cutoff(self):
        build_snapshot(output_dir=self.root / "quotes", universe_spec="sh600000,sz000001",
                       start_date="2024-05-01", end_date="2024-05-24", bs_client=SyntheticBaoStockClient())
        with CorpusWriter(self.root / "news.sqlite") as writer:
            for i, (day, stock) in enumerate(((13, "sh600000"), (15, None), (16, "sh600000"),
                                               (14, "sz000001"), (18, "sh600000"), (12, None))):
                writer.upsert_document(source="akshare_news", symbol=stock, title=str(i), abstract="news",
                                       url=f"https://example.org/{i}", version=str(i),
                                       available_at=f"2024-05-{day}T12:00:00+08:00", fulltext=f"story {i}")
            writer.finalize()
        with closing(sqlite3.connect(self.root / "fin.sqlite")) as db:
            db.executescript(SCHEMA)
            db.execute("PRAGMA user_version=1")
            for stock in ("sh600000", "sz000001"):
                db.execute("INSERT INTO symbols VALUES ('cn',?,?,'2020-01-01','9999-12-31')", (stock, stock))
                for day in (13, 16, 18):
                    db.execute("INSERT INTO reports VALUES ('cn',?,'2024-03-31',?,'income','{}',X'00')",
                               (stock, f"2024-05-{day}"))
            db.commit()
        self.cfg["data"].update(news={"path": "news.sqlite"}, financials={"path": "fin.sqlite"})
        result = self.run_config()
        self.assertEqual(result["research_rows"], {"financials": 2, "news": 3})
        with self.assertRaises(FileExistsError):
            self.run_config()
        moved = self.root / "moved"
        Path(result["output"]).rename(moved)
        with LocalSnapshotStore(moved) as store:
            self.assertEqual(store.research_store["akshare_news"].document_count(), 3)
            bars = store.read_market_table("market_daily.parquet").to_pandas()
            self.assertEqual(set(bars.symbol), {"sh600000"})
            self.assertEqual(len(bars), 5)
        view = self.root / "view"
        materialize_cutoff_view(moved, view, cutoff_date="2024-05-15")
        with LocalSnapshotStore(view) as store:
            self.assertEqual(store.research_store["akshare_news"].document_count(), 2)
        with closing(sqlite3.connect(view / "research/financials.sqlite")) as db:
            self.assertEqual(db.execute("SELECT issuer,disclosed FROM reports").fetchall(), [("sh600000","2024-05-13")])

    def test_provider_failure_does_not_publish(self):
        self.cfg["data"] = {"market": {"source": "baostock"}}
        with patch("quant_bench.collect.snapshot.build_snapshot", side_effect=RuntimeError("upstream")):
            with self.assertRaisesRegex(RuntimeError, "upstream"):
                self.run_config()
        self.assertFalse((self.root / self.cfg["output"]).exists())
