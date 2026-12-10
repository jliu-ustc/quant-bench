from test_benchmark import research_gateway
import tempfile
import unittest
from pathlib import Path

from quant_bench.contracts import CandidateError, Task
from quant_bench.collect.corpus import split_research
from quant_bench.data.snapshot.corpus import CorpusWriter, LocalResearchStore
from test_benchmark import sample


class SnapshotCorpusTests(unittest.TestCase):
    def test_stock_links_survive_copy_cutoff_and_legacy_migration(self):
        from contextlib import closing
        from datetime import date, datetime, timezone
        import sqlite3
        from quant_bench.data.snapshot.corpus import StockNewsQuery
        from quant_bench.data.snapshot.verify import _truncate_sqlite_corpus

        with tempfile.TemporaryDirectory() as tmp:
            base, view, scoped, legacy = [Path(tmp) / name for name in ("base", "view", "scoped", "legacy")]
            a, b = "sh600000", "sz000001"
            source = "akshare_reports"
            kwargs = dict(source=source, title="分红", abstract="报告", version="v1",
                          url="https://example.org/report", available_at="2024-01-01T10:00:00+08:00")
            with CorpusWriter(base) as writer:
                for stock in (a, b):
                    writer.upsert_document(symbol=stock, **kwargs)
                writer.finalize()
            _truncate_sqlite_corpus(base, view, date(2024, 2, 1))
            with CorpusWriter(scoped) as writer:
                writer.copy_sources(view, (source,), symbols=[a])
                writer.finalize()
            cutoff = datetime(2024, 3, 1, tzinfo=timezone.utc)
            def counts(path):
                with closing(LocalResearchStore(path)) as store:
                    return [len(store.search_stock_news(source, StockNewsQuery(stock, "分红"), cutoff)[0])
                            for stock in (None, a, b)]
            self.assertEqual(counts(view), [1, 1, 1])
            self.assertEqual(counts(scoped), [1, 1, 0])

            # Reproduce a previous release with one stock in documents.symbol.
            legacy.write_bytes(base.read_bytes())
            with closing(sqlite3.connect(legacy)) as db:
                db.execute("DROP TABLE document_symbols")
                db.execute("UPDATE documents SET symbol=?", (a,))
                db.commit()
            self.assertEqual(counts(legacy), [1, 1, 0])
            with CorpusWriter(legacy) as writer:
                writer.upsert_document(symbol=b, **kwargs)
                writer.finalize()
            self.assertEqual(counts(legacy), [1, 1, 1])

    def test_typed_enrichment_reopens_same_database(self):
        from contextlib import closing
        from datetime import datetime, timezone
        from unittest.mock import patch
        import json
        from quant_bench.collect.corpus import enrich_snapshot_corpus
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"research").mkdir()
            papers = root/"research/papers.sqlite"
            def add(writer, version):
                writer.upsert_document(source="arxiv", title="Market signals", abstract=version,
                    version=version, available_at="2023-01-01T00:00:00Z", url="https://arxiv.org/abs/"+version)
            with CorpusWriter(papers) as writer:
                add(writer, "2212.00001v1")
                writer.finalize()
            manifest = {"snapshot_id":"fixture","coverage":{"first_date":"2022-01-01","last_date":"2023-12-31"},
                        "files":{"research/papers.sqlite":{}}}
            (root/"manifest.json").write_text(json.dumps(manifest))
            def ingest(writer, *args, **kwargs):
                add(writer, "2212.00002v1")
                return {"added":1}
            with patch("quant_bench.collect.corpus._ingest_arxiv_bulk", side_effect=ingest), patch(
                    "quant_bench.collect.corpus.verify_snapshot", return_value={"checks":{}}):
                report = enrich_snapshot_corpus(root,sources=("arxiv",))
            self.assertEqual(report["total_documents"], 2)
            self.assertEqual(json.loads((root/"manifest.json").read_text())["files"]["research/papers.sqlite"]["rows"],2)
            self.assertFalse((root/"research/research_corpus.sqlite").exists())
            with closing(LocalResearchStore(papers)) as store:
                self.assertEqual(store.document_count(), 2)
                rows, status = store.search_source("arxiv","2212.00002v1",datetime(2024,1,1,tzinfo=timezone.utc))
                self.assertEqual((status, len(rows)), ("ok",1))

    def test_uncovered_report_symbol_does_not_end_collection(self):
        from datetime import datetime, timezone
        from unittest.mock import patch
        from quant_bench.collect.corpus import collect_documents
        data = [([], "no_coverage"), ([dict(title="Analyst report", abstract="EPS estimates",
            version="r1", available_at="2023-06-01T00:00:00+00:00",url="https://example.org/r1")], "ok")]
        with tempfile.TemporaryDirectory() as tmp, patch("quant_bench.collect.corpus.research_sources.collect",side_effect=data):
            with self.assertLogs("quant_bench.collect.corpus", level="INFO") as log:
                total = collect_documents("reports", {"source":"akshare_reports"}, ["AAA","BBB"],
                    datetime(2023,1,1,tzinfo=timezone.utc),datetime(2024,1,1,tzinfo=timezone.utc),Path(tmp)/"reports.sqlite")
            self.assertIn("akshare_reports has no reports for AAA", log.output[0])
            self.assertEqual(total,1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "research_corpus.sqlite"
        self.task = Task.model_validate(
            dict(
                sample("factor").model_dump(),
                research_cutoff="2023-12-04T00:00:00+08:00",
                research_sources=[
                    "arxiv",
                    "openreview",
                    "github",
                    "cninfo_announcements",
                    "akshare_news",
                    "akshare_reports",
                    "alternative_news_cctv",
                ],
            )
        )
        with CorpusWriter(self.db_path) as w:
            # Boundary timestamps around previous Shanghai calendar day 2023-12-03T23:59:59.999999+08:00
            # = 2023-12-03T15:59:59.999999Z
            w.upsert_document(
                source="arxiv",
                title="Cross-Sectional Momentum Alpha",
                abstract="Formulaic factor discovery using rank correlation.",
                version="2311.00001v1",
                url="https://arxiv.org/abs/2311.00001v1",
                available_at="2023-12-03T15:59:59.999999+00:00",
                authors=["Alice"],
                fulltext="Full text of cross-sectional momentum alpha paper.",
            )
            w.upsert_document(
                source="arxiv",
                title="Future Momentum Leakage Paper",
                abstract="Formulaic factor discovery from future.",
                version="2312.99999v1",
                url="https://arxiv.org/abs/2312.99999v1",
                available_at="2023-12-03T16:00:00+00:00",
                authors=["Bob"],
                fulltext="Should never be visible!",
            )
            w.upsert_document(
                source="cninfo_announcements",
                symbol="sh600000",
                title="浦发银行2023年度利润分配及分红实施方案公告",
                abstract="浦发银行2023年度利润分配及分红实施方案公告",
                version="1219999001",
                url="https://static.cninfo.com.cn/finalpage/2023-11-15/1219999001.PDF",
                available_at="2023-11-15T18:00:00+08:00",
                fulltext="每股派发现金红利0.32元人民币，股权登记日2023-11-20。",
            )
            w.upsert_document(
                source="akshare_news",
                symbol="sh600000",
                title="浦发银行季度营收稳健",
                abstract="分析指出浦发银行三季度净息差企稳，分红比例稳定。",
                version="sha256:news1",
                url="https://finance.eastmoney.com/a/1.html",
                available_at="2023-11-20T09:30:00+08:00",
                mime="text/plain",
            )
            w.upsert_document(
                source="alternative_news_cctv",
                broadcast_date="2023-12-01",
                title="新闻联播聚焦金融服务实体经济",
                abstract="会议强调引导长期资金入市，提升资本市场稳定性。",
                version="sha256:cctv1",
                url="https://tv.cctv.com/lm/xwlb/day/20231201.shtml",
                available_at="2023-12-01T23:59:59.999999+08:00",
                mime="text/plain",
            )
            w.upsert_document(
                source="github",
                title="microsoft/qlib/qlib/ops.py",
                abstract="class Rank(Rolling): pass",
                version="a" * 40,
                evidence="a" * 40,
                url="https://github.com/microsoft/qlib",
                available_at="2023-10-01T00:00:00+00:00",
            )
            w.upsert_document(
                source="duckduckgo",
                title="Shrinkage Covariance Notes",
                abstract="Ledoit-Wolf shrinkage improves portfolio Sharpe.",
                version="sha256:ddg1",
                url="https://quant.example.org/shrinkage",
                available_at="2023-09-01T12:00:00+00:00",
                mime="text/html",
            )
            w.finalize()

        self.store = LocalResearchStore(self.db_path)
        self.addCleanup(self.store.close)
        self.materials = research_gateway(self.task, self.store)

    def test_split_preserves_sources_and_bodies(self):
        from quant_bench.data.snapshot.corpus import RESEARCH_SOURCES

        old = self.db_path.read_bytes()
        paths = split_research(self.db_path, self.db_path.parent)
        self.assertEqual(set(paths), {"papers", "news", "announcements", "code", "web"})
        self.assertEqual(self.db_path.read_bytes(), old)
        with self.assertRaises(FileExistsError):
            split_research(self.db_path, self.db_path.parent)
        stores = {}
        for kind, path in paths.items():
            store = LocalResearchStore(path)
            self.addCleanup(store.close)
            self.assertLessEqual(set(store.available_sources()), set(RESEARCH_SOURCES[kind]))
            stores.update(dict.fromkeys(RESEARCH_SOURCES[kind], store))
        self.materials = research_gateway(self.task, stores)
        self.test_exact_microsecond_cutoff_blocks_future_docs()
        self.test_cjk_two_char_and_symbol_sources_and_fulltext()

    def test_exact_microsecond_cutoff_blocks_future_docs(self):
        res = self.materials.search("factor discovery", source="arxiv")
        titles = [r["title"] for r in res["results"]]
        self.assertEqual(titles, ["Cross-Sectional Momentum Alpha"])

        # Reading fulltext works at valid cutoff, fails if as_of is pushed earlier than available_at
        rid = res["results"][0]["result_id"]
        full = self.materials.read(rid, part="fulltext")
        self.assertIn("Full text of cross-sectional momentum", full["text"])
        with self.assertRaises(CandidateError):
            self.materials.read(rid, as_of="2023-12-01")

    def test_cjk_two_char_and_symbol_sources_and_fulltext(self):
        ann = self.materials.search("sh600000 分红", source="cninfo_announcements")
        self.assertEqual(len(ann["results"]), 1)
        rid = ann["results"][0]["result_id"]
        pdf = self.materials.read(rid, part="fulltext")
        self.assertIn("0.32元", pdf["text"])
        self.assertIn("fulltext_sha256", pdf)

        news = self.materials.search("sh600000 分红", source="akshare_news")
        self.assertEqual(len(news["results"]), 1)

        cctv = self.materials.search("2023-12-01 金融", source="alternative_news_cctv")
        self.assertEqual(len(cctv["results"]), 1)

        gh = self.materials.browse_code("microsoft/qlib", "qlib/ops.py")
        self.assertEqual(len(gh["results"]), 1)
        self.assertIn("class Rank", self.materials.read(gh["results"][0]["result_id"])["text"])

        with self.assertRaises(CandidateError):
            self.materials.search("shrinkage", source="duckduckgo")
        for domain, expected in [("quant.example.org", 1), ("other.example.org", 0)]:
            docs, _ = self.store.search_source("duckduckgo", f"site:{domain} shrinkage", self.task.research_deadline)
            self.assertEqual(len(docs), expected)

    def test_naive_timestamp_rejected_at_write_time(self):
        with self.assertRaises(ValueError):
            with CorpusWriter(self.db_path) as w:
                w.upsert_document(
                    source="arxiv",
                    title="No TZ",
                    abstract="Bad",
                    version="2301.00001v1",
                    url="https://example.org",
                    available_at="2023-01-01T12:00:00",
                )


    def test_multiyear_github_picks_latest_commit_before_cutoff(self):
        with CorpusWriter(self.db_path) as w:
            w.upsert_document(
                source="github",
                title="microsoft/qlib/qlib/data/ops.py",
                abstract="# 2022 version",
                version="1" * 40,
                evidence="1" * 40,
                url="https://raw.githubusercontent.com/microsoft/qlib/" + "1" * 40 + "/qlib/data/ops.py",
                available_at="2022-11-01T00:00:00+00:00",
            )
            w.upsert_document(
                source="github",
                title="microsoft/qlib/qlib/data/ops.py",
                abstract="# 2023 version",
                version="2" * 40,
                evidence="2" * 40,
                url="https://raw.githubusercontent.com/microsoft/qlib/" + "2" * 40 + "/qlib/data/ops.py",
                available_at="2023-10-15T00:00:00+00:00",
            )
            w.upsert_document(
                source="github",
                title="microsoft/qlib/qlib/data/ops.py",
                abstract="# 2025 future version",
                version="3" * 40,
                evidence="3" * 40,
                url="https://raw.githubusercontent.com/microsoft/qlib/" + "3" * 40 + "/qlib/data/ops.py",
                available_at="2025-06-01T00:00:00+00:00",
            )
            w.finalize()
        fresh = LocalResearchStore(self.db_path)
        self.addCleanup(fresh.close)
        mat = research_gateway(self.task, fresh)
        r_2022 = mat.browse_code("microsoft/qlib", "qlib/data/ops.py", as_of="2022-12-31")
        self.assertEqual(r_2022["results"][0]["version"], "1" * 40)
        r_2023 = mat.browse_code("microsoft/qlib", "qlib/data/ops.py", as_of="2023-12-01")
        self.assertEqual(r_2023["results"][0]["version"], "2" * 40)

if __name__ == "__main__":
    unittest.main()
