import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from quant_bench.data.snapshot.corpus import CorpusWriter
from quant_bench.research.gateway import (
    AuditRejection,
    GatewayConfig,
    ResearchGateway,
    build_research_mcp_server,
    github_browse_swh,
)


VALID_SHA = "a" * 40
VALID_SNAP = "b" * 40


class FakeUpstreamAdapter:
    def __init__(self, search_responses=None, fulltext_responses=None):
        self.search_responses = search_responses or {}
        self.fulltext_responses = fulltext_responses or {}
        self.search_calls = []
        self.fulltext_calls = []

    def fetch_search(self, source, query, cutoff, timeout):
        self.search_calls.append((source, query, cutoff.isoformat()))
        handler = self.search_responses.get(source)
        if callable(handler):
            return handler(query, cutoff)
        if handler is None:
            return ([], "ok")
        if isinstance(handler, list):
            return (handler, "ok")
        return handler

    def fetch_fulltext(self, source, metadata, cutoff, timeout):
        self.fulltext_calls.append((source, metadata.get("version"), cutoff.isoformat()))
        handler = self.fulltext_responses.get(source)
        if callable(handler):
            return handler(metadata, cutoff)
        return handler if handler is not None else (None, None, "unavailable")


class TestResearchGateway(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_stock_news_search_over_mcp_stdio(self):
        import sys
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        path = self.tmp_path / "news.sqlite"
        a, b, c = "sh600000", "sz000001", "sh600036"
        def add(writer, stock, title, date, source="akshare_news"):
            writer.upsert_document(source=source, symbol=stock, title=title, abstract="document",
                                   url="https://example.org/" + title, version=title, available_at=date)

        with CorpusWriter(path) as writer:
            for stock in (a, b):
                add(writer, stock, "分红", "2024-01-01T10:00:00+08:00")
            add(writer, c, "分红不在池", "2024-02-01T10:00:00+08:00")
            add(writer, a, "分红未来", "2024-08-01T10:00:00+08:00")
            add(writer, b, "公司分红报告", "2024-01-02T10:00:00+08:00", "akshare_reports")
            for n in range(205):
                add(writer, a, f"其他{n}", "2024-03-01T10:00:00+08:00")
            writer.finalize()

        async def check():
            params = StdioServerParameters(command=sys.executable,
                env={"PYTHONPATH":str(Path(__file__).resolve().parents[1] / "src")}, args=[
                "-m", "quant_bench.research.gateway.mcp_server", "--cutoff", "2024-06-30",
                "--sources", "akshare_news,akshare_reports", "--disable-market",
                "--cache-mode", "offline_only", "--universe", f"{a},{b}", "--corpus", str(path)])
            async with stdio_client(params) as streams, ClientSession(*streams) as client:
                initialized = await client.initialize()
                self.assertIn("search_news", initialized.instructions)
                tool = next(t for t in (await client.list_tools()).tools if t.name == "search_news")
                self.assertIn("symbol", tool.model_dump(by_alias=True)["inputSchema"]["properties"])

                async def query(source="akshare_news", **args):
                    result = await client.call_tool("search_news", dict(source=source, **args))
                    self.assertFalse(result.is_error, result.content)
                    return json.loads(result.content[0].text)

                for args in ({"query":"分红"}, {"query":"分红","symbol":a}, {"query":"分红","symbol":b},
                             {"query":a + " 分红"}):
                    page = await query(**args)
                    self.assertEqual([r["title"] for r in page["results"]], ["分红"])
                self.assertFalse((await query(query="分红", as_of="2024-01-01"))["results"])
                self.assertEqual((await query(query="无匹配"))["sources"]["akshare_news"], "corpus:ok")
                reports = await query("akshare_reports", symbol=b)
                self.assertEqual([r["title"] for r in reports["results"]], ["公司分红报告"])
                denied = await client.call_tool("search_news", {"source":"akshare_news","symbol":c})
                self.assertTrue(denied.is_error)
        asyncio.run(check())

    def test_online_stock_lookup_needs_symbol(self):
        src = "akshare_reports"
        adapter = FakeUpstreamAdapter()
        config = self._make_config(allowed_sources=(src,), universe={"sh600000"})
        with ResearchGateway(config, adapter=adapter) as gateway:
            empty = gateway.search_news(query="分红", source=src)
            self.assertEqual(empty["sources"][src], "no_local_coverage")
            self.assertEqual(adapter.search_calls, [])
            gateway.search_news(query="分红", symbol="sh600000", source=src)
            self.assertEqual([(s, q) for s, q, _ in adapter.search_calls], [(src, "sh600000 分红")])

    def _make_config(self, **overrides):
        defaults = dict(
            cutoff_date="2024-06-30",
            market="cn",
            allowed_sources=("arxiv", "openreview", "cninfo_announcements", "alternative_news_cctv", "github"),
            universe={"sh600519", "sz000001"},
            cache_path=self.tmp_path / "gateway_cache.sqlite",
            audit_log_path=self.tmp_path / "audit.jsonl",
        )
        defaults.update(overrides)
        return GatewayConfig.from_cutoff_date(**defaults)

    def _read_audit_events(self):
        p = self.tmp_path / "audit.jsonl"
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_config_rejects_alphaxiv_and_semantic_scholar(self):
        with self.assertRaises(ValueError):
            self._make_config(allowed_sources=("arxiv", "alphaxiv"))
        with self.assertRaises(ValueError):
            self._make_config(allowed_sources=("arxiv", "semantic_scholar"))

    def test_ingress_auditor_rejects_illegal_requests_and_logs(self):
        adapter = FakeUpstreamAdapter()
        with ResearchGateway(self._make_config(), adapter=adapter) as gw:
            # 1. Future as_of
            with self.assertRaises(AuditRejection) as cm:
                gw.search_papers("momentum", source="arxiv", as_of="2024-07-01")
            self.assertEqual(cm.exception.code, "REJECT_FUTURE_CUTOFF")

            # 2. Timezone-naive full timestamp
            with self.assertRaises(AuditRejection) as cm:
                gw.search_papers("momentum", source="arxiv", as_of="2024-06-01T12:00:00")
            self.assertEqual(cm.exception.code, "REJECT_INVALID_CUTOFF")

            # 3. Forbidden sources (alphaxiv / semantic_scholar / duckduckgo)
            for bad_src in ("alphaxiv", "semantic_scholar", "duckduckgo"):
                with self.assertRaises(AuditRejection) as cm:
                    gw.search("momentum", source=bad_src)
                self.assertEqual(cm.exception.code, "REJECT_SOURCE_FORBIDDEN")

            # 4. Wrong category
            with self.assertRaises(AuditRejection) as cm:
                gw.search_papers("owner/repo", source="github")
            self.assertEqual(cm.exception.code, "REJECT_WRONG_CATEGORY")

            # 5. Out-of-universe symbol & future start_date
            with self.assertRaises(AuditRejection) as cm:
                gw.search_news("sh601318 earnings", source="cninfo_announcements")
            self.assertEqual(cm.exception.code, "REJECT_SYMBOL_OUT_OF_UNIVERSE")

            with self.assertRaises(AuditRejection) as cm:
                gw.search_news("sh600519 earnings", source="cninfo_announcements", start_date="2024-07-10")
            self.assertEqual(cm.exception.code, "REJECT_FUTURE_START_DATE")

            # 6. Future CCTV date
            with self.assertRaises(AuditRejection) as cm:
                gw.search_news("2024-07-01", source="alternative_news_cctv")
            self.assertEqual(cm.exception.code, "REJECT_FUTURE_DATE")

            # 7. GitHub path traversal & bad repo
            for bad_path in ("../etc/passwd", "/abs/path", "src/../../secret", "a\\b"):
                with self.assertRaises(AuditRejection) as cm:
                    gw.browse_code("microsoft/qlib", bad_path)
                self.assertEqual(cm.exception.code, "REJECT_PATH_TRAVERSAL")
            with self.assertRaises(AuditRejection) as cm:
                gw.browse_code("not-a-valid-repo", "README.md")
            self.assertEqual(cm.exception.code, "REJECT_INVALID_REPO")

        # Zero upstream calls should have happened!
        self.assertEqual(len(adapter.search_calls), 0)
        reject_events = [e for e in self._read_audit_events() if e["event"] == "audit_reject"]
        self.assertGreaterEqual(len(reject_events), 10)

    def test_multi_source_news_checks_stock_before_any_lookup(self):
        adapter = FakeUpstreamAdapter()
        cfg = self._make_config(allowed_sources=("akshare_reports", "cninfo_announcements",
                                                 "akshare_news", "alternative_news_cctv"))
        for mode in ("offline_only", "read_write"):
            from dataclasses import replace
            with ResearchGateway(replace(cfg, cache_mode=mode), adapter=adapter) as gateway:
                for source in ("all", "akshare_news", "cninfo_announcements", "akshare_reports"):
                    with self.assertRaises(AuditRejection) as rejected:
                        gateway.search_news("sh601318", source=source)
                    self.assertEqual(rejected.exception.code, "REJECT_SYMBOL_OUT_OF_UNIVERSE")
                self.assertEqual(adapter.search_calls, [])
                result = gateway.search_news("sh600519", source="all")
                self.assertEqual(set(result["sources"]), {"akshare_reports", "cninfo_announcements", "akshare_news"})
                if mode == "offline_only":
                    self.assertEqual(adapter.search_calls, [])
                else:
                    self.assertEqual(len(adapter.search_calls), 3)

    def test_us_market_timezone_cutoff(self):
        cfg = self._make_config(market="us", cutoff_date="2024-06-30", universe=None)
        adapter = FakeUpstreamAdapter()
        with ResearchGateway(cfg, adapter=adapter) as gw:
            res = gw.search_papers("factor", source="arxiv")
            # Decision 2024-06-30 in America/New_York -> cutoff is 2024-06-29T23:59:59.999999-04:00
            self.assertTrue(res["cutoff"].startswith("2024-06-29T23:59:59"))
            self.assertTrue(res["cutoff"].endswith("-04:00"))

    def test_egress_verifier_drops_pit_leaks_and_strips_future_metadata(self):
        adapter = FakeUpstreamAdapter(
            search_responses={
                "arxiv": [
                    # Valid v1 paper with forbidden future metadata that must be stripped
                    {
                        "title": "Valid Alpha Factor Paper",
                        "abstract": "Cross-sectional momentum study.",
                        "version": "2305.01234v1",
                        "available_at": "2023-06-01T00:00:00+00:00",
                        "source": "arxiv",
                        "stars": 99999,
                        "ai_overview": "Leaked 2026 summary",
                        "updated_at": "2026-01-01T00:00:00+00:00",
                    },
                    # Future paper (must be dropped)
                    {
                        "title": "Future 2025 Paper",
                        "abstract": "Leaked future result.",
                        "version": "2501.00001v1",
                        "available_at": "2025-02-01T00:00:00+00:00",
                        "source": "arxiv",
                    },
                    # Non-v1 paper (must be dropped!)
                    {
                        "title": "Revised v2 Paper",
                        "abstract": "Revised after cutoff.",
                        "version": "2305.09999v2",
                        "available_at": "2023-06-01T00:00:00+00:00",
                        "source": "arxiv",
                    },
                ],
                "github": [
                    # Unpinned branch (must be dropped)
                    {
                        "title": "org/repo/main.py",
                        "abstract": "print('future')",
                        "version": "main",
                        "evidence": VALID_SNAP,
                        "available_at": "2024-05-01T00:00:00+00:00",
                        "source": "github",
                    },
                    # Valid SWH-pinned revision
                    {
                        "title": "org/repo/alpha.py",
                        "abstract": "def alpha(): return 1",
                        "version": VALID_SHA,
                        "evidence": VALID_SNAP,
                        "available_at": "2024-05-01T00:00:00+00:00",
                        "source": "github",
                        "entry_kind": "file",
                        "stargazers_count": 50000,
                    },
                ],
            }
        )
        with ResearchGateway(self._make_config(), adapter=adapter) as gw:
            papers = gw.search_papers("momentum", source="arxiv")
            self.assertEqual(len(papers["results"]), 1)
            item = papers["results"][0]
            self.assertEqual(item["version"], "2305.01234v1")
            self.assertNotIn("stars", item)
            self.assertNotIn("ai_overview", item)
            self.assertNotIn("updated_at", item)

            code = gw.browse_code("org/repo", "alpha.py")
            self.assertEqual(len(code["results"]), 1)
            citem = code["results"][0]
            self.assertEqual(citem["version"], VALID_SHA)
            self.assertNotIn("stargazers_count", citem)

        drops = [e for e in self._read_audit_events() if e["event"] == "audit_drop_pit_leak"]
        reasons = {d["reason"] for d in drops}
        self.assertIn("pit_future_or_missing_timestamp", reasons)
        self.assertIn("pit_non_v1_arxiv", reasons)
        self.assertIn("pit_unpinned_github_revision", reasons)

    def test_persistent_cache_search_and_cross_query_document_reuse(self):
        paper_doc = {
            "title": "Cross-Sectional Momentum",
            "abstract": "Short abstract text.",
            "version": "2301.12345v1",
            "available_at": "2023-02-01T00:00:00+00:00",
            "source": "arxiv",
        }
        adapter1 = FakeUpstreamAdapter(
            search_responses={"arxiv": [paper_doc]},
            fulltext_responses={"arxiv": ("FULL PAPER MARKDOWN " * 300, None, "ok")},
        )
        cfg = self._make_config()
        with ResearchGateway(cfg, adapter=adapter1) as gw1:
            r1 = gw1.search_papers("momentum", source="arxiv")
            self.assertEqual(len(adapter1.search_calls), 1)
            rid1 = r1["results"][0]["result_id"]
            ft1 = gw1.read(rid1, part="fulltext")
            self.assertTrue(ft1["text"].startswith("FULL PAPER MARKDOWN"))
            self.assertIsNotNone(ft1["next_offset"])
            self.assertEqual(len(adapter1.fulltext_calls), 1)

        # Second gateway instance: exact search hits search_cache -> 0 upstream calls!
        adapter2 = FakeUpstreamAdapter(
            search_responses={"arxiv": [paper_doc]},
            fulltext_responses={"arxiv": ("SHOULD NOT BE CALLED", None, "ok")},
        )
        with ResearchGateway(cfg, adapter=adapter2) as gw2:
            r2 = gw2.search_papers("momentum", source="arxiv")
            self.assertEqual(r2["sources"]["arxiv"], "cache:ok")
            self.assertEqual(len(adapter2.search_calls), 0)

            # Different keyword query misses search_cache (preserves ranking fairness),
            # but fulltext read hits global immutable document_cache -> 0 upstream fulltext calls!
            r3 = gw2.search_papers("cross sectional return", source="arxiv")
            self.assertEqual(len(adapter2.search_calls), 1)
            rid3 = r3["results"][0]["result_id"]
            ft3 = gw2.read(rid3, part="fulltext")
            self.assertTrue(ft3["text"].startswith("FULL PAPER MARKDOWN"))
            self.assertEqual(len(adapter2.fulltext_calls), 0)

        # Offline-only mode: hits cached search, refuses uncached query without calling upstream!
        adapter3 = FakeUpstreamAdapter(search_responses={"arxiv": [paper_doc]})
        cfg_offline = self._make_config(cache_mode="offline_only")
        with ResearchGateway(cfg_offline, adapter=adapter3) as gw3:
            cached_res = gw3.search_papers("momentum", source="arxiv")
            self.assertEqual(len(cached_res["results"]), 1)
            miss_res = gw3.search_papers("brand new unseen query", source="arxiv")
            self.assertEqual(miss_res["results"], [])
            self.assertEqual(miss_res["sources"]["arxiv"], "offline_miss")
            self.assertEqual(len(adapter3.search_calls), 0)

    def test_tier0_local_corpus_priority(self):
        corpus_db = self.tmp_path / "corpus.sqlite"
        with CorpusWriter(corpus_db) as writer:
            writer.upsert_document(
                source="arxiv",
                version="2208.05555v1",
                title="Local MinerU Volatility Factor",
                abstract="Abstract from local corpus.",
                available_at="2022-09-01T00:00:00+00:00",
                url="https://arxiv.org/abs/2208.05555v1",
                authors=["Alice"],
                evidence="2022-09",
                fulltext="# Full MinerU Markdown\nEquation: $\\alpha_t = r_t / \\sigma_t$",
            )
            writer.finalize()

        adapter = FakeUpstreamAdapter()
        cfg = self._make_config(corpus_path=corpus_db, allow_arxiv_online_fallback=False)
        with ResearchGateway(cfg, adapter=adapter) as gw:
            res = gw.search_papers("Volatility Factor", source="arxiv")
            self.assertEqual(res["sources"]["arxiv"], "corpus:ok")
            self.assertEqual(len(res["results"]), 1)
            rid = res["results"][0]["result_id"]
            ft = gw.read(rid, part="fulltext")
            self.assertIn("Full MinerU Markdown", ft["text"])
            # Strictly earlier as_of must be rejected even on local corpus document!
            with self.assertRaises(AuditRejection) as cm:
                gw.read(rid, part="text", as_of="2022-08-15")
            self.assertEqual(cm.exception.code, "REJECT_FUTURE_CUTOFF")
        self.assertEqual(len(adapter.search_calls), 0)
        self.assertEqual(len(adapter.fulltext_calls), 0)

    def test_github_swh_directory_and_file_browse(self):
        root_dir_sha = "c" * 40
        sub_dir_sha = "d" * 40
        file_sha = "e" * 40

        def fake_swh_get(url, **params):
            resp = MagicMock()
            if url.endswith("/visits/"):
                resp.json.return_value = [
                    {"visit": 2, "origin": "https://github.com/org/repo", "status": "full", "snapshot": "f" * 40, "date": "2025-01-01T00:00:00+00:00"},
                    {"visit": 1, "origin": "https://github.com/org/repo", "status": "full", "snapshot": VALID_SNAP, "date": "2024-05-10T00:00:00+00:00"},
                ]
            elif f"/snapshot/{VALID_SNAP}/" in url:
                resp.json.return_value = {"branches": {"HEAD": {"target": VALID_SHA, "target_type": "revision"}}}
            elif f"/revision/{VALID_SHA}/" in url:
                resp.json.return_value = {"directory": root_dir_sha}
            elif f"/directory/{root_dir_sha}/" in url:
                resp.json.return_value = [
                    {"name": "src", "type": "dir", "target": sub_dir_sha},
                    {"name": "README.md", "type": "file", "target": file_sha, "length": 128},
                ]
            elif f"/directory/{sub_dir_sha}/" in url:
                resp.json.return_value = [
                    {"name": "factor.py", "type": "file", "target": file_sha, "length": 42},
                ]
            else:
                raise AssertionError(f"unexpected SWH URL: {url}")
            return resp

        cutoff = datetime(2024, 6, 29, 23, 59, 59, tzinfo=timezone.utc)
        with patch("quant_bench.research.gateway.adapters._swh_get", side_effect=fake_swh_get):
            # 1. Directory browse at repo root
            docs, status = github_browse_swh("org/repo", "", cutoff)
            self.assertEqual(status, "ok")
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["entry_kind"], "directory")
            self.assertEqual(docs[0]["version"], VALID_SHA)
            self.assertEqual(docs[0]["evidence"], VALID_SNAP)
            self.assertIn("src/", docs[0]["abstract"])
            self.assertIn("README.md", docs[0]["abstract"])

            # 2. Subdirectory browse
            sub_docs, _ = github_browse_swh("org/repo", "src", cutoff)
            self.assertEqual(sub_docs[0]["entry_kind"], "directory")
            self.assertIn("factor.py", sub_docs[0]["abstract"])

            # 3. File read at pinned SHA
            raw_resp = MagicMock()
            raw_resp.status_code = 200
            raw_resp.iter_content.return_value = [b"def factor(): return 42\n"]
            raw_resp.__enter__.return_value = raw_resp
            raw_resp.__exit__.return_value = False
            with patch("quant_bench.research.gateway.adapters.requests.get", return_value=raw_resp) as mget:
                f_docs, _ = github_browse_swh("org/repo", "src/factor.py", cutoff)
                self.assertEqual(f_docs[0]["entry_kind"], "file")
                self.assertIn("return 42", f_docs[0]["abstract"])
                called_url = mget.call_args[0][0]
                self.assertIn(f"/org/repo/{VALID_SHA}/src/factor.py", called_url)

    def test_mcp_server_end_to_end_tools_and_rejections(self):
        adapter = FakeUpstreamAdapter(
            search_responses={
                "arxiv": [
                    {
                        "title": "Momentum Factor",
                        "abstract": "Paper abstract body.",
                        "version": "2303.00001v1",
                        "available_at": "2023-04-01T00:00:00+00:00",
                        "source": "arxiv",
                    }
                ],
                "cninfo_announcements": [
                    {
                        "title": "sh600519 2023 Annual Report",
                        "abstract": "Revenue grew 18%.",
                        "version": "cninfo:2024-04-03",
                        "url": "https://static.cninfo.com.cn/finalpage/2024-04-03/123.pdf",
                        "available_at": "2024-04-03T00:00:00+08:00",
                        "source": "cninfo_announcements",
                    }
                ],
                "github": [
                    {
                        "title": "microsoft/qlib",
                        "abstract": "dir   qlib/\nfile  README.md (1024 B)",
                        "version": VALID_SHA,
                        "evidence": VALID_SNAP,
                        "available_at": "2024-05-01T00:00:00+00:00",
                        "source": "github",
                        "entry_kind": "directory",
                    }
                ],
            }
        )

        async def _run_mcp():
            with ResearchGateway(self._make_config(), adapter=adapter) as gw:
                server = build_research_mcp_server(gw)
                tools = await server.list_tools()
                names = {t.name for t in tools}
                self.assertEqual(
                    names,
                    {"search_papers", "search_news", "browse_code", "read_document", "compute_result", "aggregate_result", "get_market_bars", "summarize_market_bars", "get_universe_members", "get_trading_calendar", "get_symbol_meta"},
                )

                def _decode(res):
                    if isinstance(res, tuple):
                        return res[1]
                    self.assertFalse(getattr(res, "is_error", False), msg=res)
                    if getattr(res, "structured_content", None) is not None:
                        return res.structured_content
                    return json.loads(res.content[0].text)

                # Valid paper search via MCP
                structured = _decode(await server.call_tool("search_papers", {"query": "Momentum", "source": "arxiv"}))
                self.assertEqual(len(structured["results"]), 1)
                rid = structured["results"][0]["result_id"]

                # Valid read_document via MCP
                read_data = _decode(await server.call_tool("read_document", {"result_id": rid, "part": "text"}))
                self.assertEqual(read_data["text"], "Paper abstract body.")

                # Valid news & code tools via MCP
                news_data = _decode(await server.call_tool("search_news", {"query": "sh600519 Annual", "source": "cninfo_announcements"}))
                self.assertEqual(len(news_data["results"]), 1)

                code_data = _decode(await server.call_tool("browse_code", {"repo": "microsoft/qlib", "path": ""}))
                self.assertEqual(code_data["results"][0]["entry_kind"], "directory")

                # Illegal requests return CallToolResult(is_error=True) with structured rejection code
                bad_src = await server.call_tool("search_papers", {"query": "alpha", "source": "alphaxiv"})
                self.assertTrue(getattr(bad_src, "is_error", False))
                self.assertIn("REJECT_SOURCE_FORBIDDEN", bad_src.content[0].text)

                bad_date = await server.call_tool("search_papers", {"query": "alpha", "as_of": "2025-01-01"})
                self.assertTrue(getattr(bad_date, "is_error", False))
                self.assertIn("REJECT_FUTURE_CUTOFF", bad_date.content[0].text)

        asyncio.run(_run_mcp())



    def test_transient_error_not_cached_and_budget_enforced(self):
        calls = {"n": 0}
        def flaky(query, cutoff):
            calls["n"] += 1
            if calls["n"] == 1:
                return [], "timeout"
            return ([{
                "title": "Recovered Paper",
                "abstract": "Recovered ok.",
                "version": "2304.00001v1",
                "available_at": "2023-05-01T00:00:00+00:00",
                "source": "arxiv",
            }], "ok")

        adapter = FakeUpstreamAdapter(search_responses={"arxiv": flaky})
        cfg = self._make_config(max_calls=2)
        with ResearchGateway(cfg, adapter=adapter) as gw:
            r1 = gw.search_papers("flaky", source="arxiv")
            self.assertEqual(r1["sources"]["arxiv"], "timeout")
            # Second call in a fresh gateway must NOT hit cache for timeout, so it recovers
        with ResearchGateway(cfg, adapter=adapter) as gw2:
            r2 = gw2.search_papers("flaky", source="arxiv")
            self.assertEqual(r2["sources"]["arxiv"], "ok")
            self.assertEqual(len(r2["results"]), 1)
            # Budget max_calls=2: 2nd call succeeds, 3rd call rejected
            gw2.read(r2["results"][0]["result_id"])
            with self.assertRaises(AuditRejection) as cm:
                gw2.search_papers("another", source="arxiv")
            self.assertEqual(cm.exception.code, "REJECT_BUDGET_EXHAUSTED")

if __name__ == "__main__":
    unittest.main()
