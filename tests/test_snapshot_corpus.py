import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

from quant_bench.contracts import CandidateError, Task
from quant_bench.data.snapshot.corpus import CorpusWriter, LocalMaterials, LocalResearchStore
from quant_bench.data.builder.corpus import split_research
from test_benchmark import sample


class SnapshotCorpusTests(unittest.TestCase):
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
                    "semantic_scholar",
                    "github",
                    "cninfo_announcements",
                    "akshare_news",
                    "akshare_reports",
                    "alternative_news_cctv",
                    "duckduckgo",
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
        self.materials = LocalMaterials(self.task, Mock(), time.monotonic() + 30, self.store)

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
        self.materials = LocalMaterials(self.task, Mock(), time.monotonic() + 30, stores)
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
        self.assertIn("pdf_sha256", pdf)

        news = self.materials.search("sh600000 分红", source="akshare_news")
        self.assertEqual(len(news["results"]), 1)

        cctv = self.materials.search("2023-12-01 金融", source="alternative_news_cctv")
        self.assertEqual(len(cctv["results"]), 1)

        gh = self.materials.search("microsoft/qlib qlib/ops.py", source="github")
        self.assertEqual(len(gh["results"]), 1)
        self.assertIn("class Rank", self.materials.read(gh["results"][0]["result_id"])["text"])

        ddg = self.materials.search("site:quant.example.org shrinkage", source="duckduckgo")
        self.assertEqual(len(ddg["results"]), 1)
        ddg_miss = self.materials.search("site:other.example.org shrinkage", source="duckduckgo")
        self.assertEqual(len(ddg_miss["results"]), 0)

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
                url="https://raw.githubusercontent.com/microsoft/qlib/" + "1" * 40 + "/qlib/data/ops.py",
                available_at="2022-11-01T00:00:00+00:00",
            )
            w.upsert_document(
                source="github",
                title="microsoft/qlib/qlib/data/ops.py",
                abstract="# 2023 version",
                version="2" * 40,
                url="https://raw.githubusercontent.com/microsoft/qlib/" + "2" * 40 + "/qlib/data/ops.py",
                available_at="2023-10-15T00:00:00+00:00",
            )
            w.upsert_document(
                source="github",
                title="microsoft/qlib/qlib/data/ops.py",
                abstract="# 2025 future version",
                version="3" * 40,
                url="https://raw.githubusercontent.com/microsoft/qlib/" + "3" * 40 + "/qlib/data/ops.py",
                available_at="2025-06-01T00:00:00+00:00",
            )
            w.finalize()
        fresh = LocalResearchStore(self.db_path)
        self.addCleanup(fresh.close)
        mat = LocalMaterials(self.task, Mock(), time.monotonic() + 30, fresh)
        r_2022 = mat.search("microsoft/qlib qlib/data/ops.py", source="github", as_of="2022-12-31")
        self.assertEqual(r_2022["results"][0]["version"], "1" * 40)
        r_2023 = mat.search("microsoft/qlib qlib/data/ops.py", source="github", as_of="2023-12-01")
        self.assertEqual(r_2023["results"][0]["version"], "2" * 40)

if __name__ == "__main__":
    unittest.main()
