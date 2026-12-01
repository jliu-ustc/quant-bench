import io
import hashlib
import json
import subprocess
import time
import unittest
from datetime import datetime
from unittest.mock import MagicMock, Mock, patch

import requests

from quant_bench.contracts import CandidateError, DataUnavailable, Task
from quant_bench.data import web_research as web
from quant_bench.data.research_material import Materials
from quant_bench.data.research_sources import collect
from test_benchmark import sample


CUTOFF = datetime.fromisoformat("2023-12-01T00:00:00+00:00")
URL = "https://example.org/research"
STAMP = "2023-11-30T15:59:59Z"
LIVE = "private-to-the-live-index"


def response(status=200, body=b"", data=None):
    r = requests.Response()
    r.status_code, r._content = status, json.dumps(data).encode() if data is not None else body
    return r


class WebResearchTests(unittest.TestCase):
    @patch.object(web.OnlineSkill, "fetch")
    def test_cctv_dated_transcript_and_coverage(self, fetch):
        src = "alternative_news_cctv"
        row = dict(date="20231130", title="经济", content="历史报道")
        fetch.return_value = [row, row, dict(row, content="另一条报道"), dict(row, date="20231201"), dict(row, content=" ")]
        docs, status = collect(src, ("2023-11-30", "经济"), CUTOFF)
        fetch.assert_called_once_with(src, {"date": "20231130"})
        self.assertEqual(status, "ok")
        self.assertEqual({d["abstract"] for d in docs}, {"历史报道", "另一条报道"})
        self.assertEqual(len({d["version"] for d in docs}), 2)
        self.assertEqual(docs[0]["available_at"], "2023-11-30T23:59:59.999999+08:00")
        self.assertEqual(collect(src, ("2023-11-30", "无匹配"), CUTOFF), ([], "ok"))
        fetch.return_value = []
        self.assertEqual(collect(src, ("2023-11-30", ""), CUTOFF), ([], "no_coverage"))

    @patch.object(web.OnlineSkill, "fetch")
    def test_cctv_tool_cutoff_and_pinned_body(self, fetch):
        src = "alternative_news_cctv"
        task = Task.model_validate(dict(sample("factor").model_dump(), research_sources=[src]))
        material = Materials(task, Mock(), time.monotonic()+30)
        with patch("quant_bench.data.research_material.retrieve", side_effect=lambda s, q, c, t: collect(s, q, c)) as worker:
            for query in ("2023-12-01", "2023-11-31", "sh600036", "20231130"):
                with self.assertRaises(CandidateError):
                    material.search(query, src, as_of="2023-12-01")
            worker.assert_not_called()
            fetch.return_value = [dict(date="20231130", title="经济", content="正文"*2400)]
            page = material.search("2023-11-30 经济", src, as_of="2023-12-01")
            handle = page["results"][0]["result_id"]
            with self.assertRaises(CandidateError):
                material.read(handle, as_of="2023-11-30")
            page1 = material.read(handle)
            page2 = material.read(handle, offset=page1["next_offset"])
            self.assertEqual(page1["text"]+page2["text"], "正文"*2400)
            self.assertEqual(worker.call_count, 1)

    def test_cninfo_interval_id_dedup_and_exact_original_pdf(self):
        row = {"代码": "600036", "公告标题": "董事会决议", "公告时间": "2023-11-29",
               "公告链接": "http://www.cninfo.com.cn/new/disclosure/detail?announcementId=123"}
        rows = [row, row, {**row, "公告时间": "2023-12-01"}, {**row, "公告时间": "2023-10-30"},
                {**row, "代码": "600000"}, {**row, "公告标题": "其他"}, {**row, "公告链接": "http://example.org/123"}]
        with patch.object(web.OnlineSkill, "fetch", return_value=rows) as fetch:
            docs, status = web.announcements(("sh600036 董事会", "2023-11-01"), CUTOFF)
        fetch.assert_called_once_with("stock_zh_a_disclosure_report_cninfo",
            {"symbol": "600036", "market": "沪深京", "start_date": "20231101", "end_date": "20231201"})
        self.assertEqual(status, "ok")
        self.assertEqual([d["url"] for d in docs], ["https://static.cninfo.com.cn/finalpage/2023-11-29/123.PDF"])

    def test_cninfo_metadata_survives_pdf_failure_and_t_minus_one(self):
        task = sample("factor").model_copy(update={"research_sources": ("cninfo_announcements",)})
        materials = Materials(task, lambda *a, **kw: None, time.monotonic() + 60)
        doc = dict(title="公告", abstract="公告", source="cninfo_announcements", version="123",
                   url="https://static.cninfo.com.cn/finalpage/2023-11-29/123.PDF", available_at=STAMP)
        with patch("quant_bench.data.research_material.retrieve",
                   side_effect=[([doc], "ok"), ([], "unavailable"), (["正文", "abc"], "ok")]) as retrieve:
            page = materials.search("sh600036", "cninfo_announcements", as_of="2023-12-01", start_date="2023-11-01")
            entry, = page["results"]
            self.assertEqual(entry["title"], "公告")
            handle = entry["result_id"]
            with self.assertRaisesRegex(CandidateError, "invalid research cutoff"):
                materials.read(handle, as_of="2023-11-30")
            with self.assertRaisesRegex(DataUnavailable, "announcement PDF unavailable"):
                materials.read(handle)
            self.assertEqual(materials.read(handle)["text"], "正文")
            self.assertEqual(materials.read(handle)["pdf_sha256"], "abc")
            self.assertEqual(retrieve.call_count, 3)

    def setUp(self):
        task = Task.model_validate(dict(sample("factor").model_dump(), research_cutoff=CUTOFF,
                                        research_sources=["duckduckgo", "akshare_news", "akshare_reports"]))
        self.material = Materials(task, Mock(), time.monotonic() + 30)

    def attempts(self):
        return [(entry.kwargs["attempt"], entry.kwargs["status"]) for entry in self.material.event.call_args_list
                if entry.args == ("research_attempt",)]

    @patch("quant_bench.data.research_material.time.sleep")
    @patch.object(web.requests, "get")
    def test_duckduckgo_retries_three_times_after_initial_block(self, http, sleep):
        http.return_value = response(202)
        with patch("quant_bench.data.research_material.retrieve",
                   side_effect=lambda src, q, cut, seconds: collect(src, q, cut)):
            page = self.material.search("earnings", source="duckduckgo")
            self.assertEqual(self.material.search("earnings", source="duckduckgo", offset=5)["results"], [])
        self.assertEqual(page["sources"], {"duckduckgo": "blocked"})
        self.assertEqual(http.call_count, 4)
        self.assertEqual(self.attempts(), [(i, "blocked") for i in range(1, 5)])
        self.assertEqual([entry.args[0] for entry in sleep.call_args_list], [1, 2, 4])

    @patch("quant_bench.data.research_material.time.sleep")
    @patch("quant_bench.data.research_material.subprocess.run")
    def test_report_worker_timeout_then_success(self, worker, sleep):
        row = dict(title="Report", abstract="Archived text", source="akshare_reports", url=URL,
                   available_at=STAMP, version="v1")
        worker.side_effect = [subprocess.TimeoutExpired("source", 60),
                              Mock(stdout=json.dumps([[row], "ok"]))]
        page = self.material.search("sh600036", source="akshare_reports")
        self.assertEqual(page["sources"]["akshare_reports"], "ok")
        self.assertEqual(self.material.read(page["results"][0]["result_id"])["text"], "Archived text")
        self.assertEqual(self.attempts(), [(1, "timeout"), (2, "ok")])
        self.assertEqual(worker.call_args_list[0].kwargs["input"], worker.call_args_list[1].kwargs["input"])
        sleep.assert_called_once_with(1)

    @patch("quant_bench.data.research_material.time.sleep")
    @patch("quant_bench.data.research_material.retrieve")
    def test_duckduckgo_block_and_timeout_share_retry_limit(self, get, sleep):
        statuses = ["blocked", "timeout", "blocked", "timeout"]
        get.side_effect = [([], status) for status in statuses]
        page = self.material.search("earnings", source="duckduckgo")
        self.assertEqual(page["sources"], {"duckduckgo": "timeout"})
        self.assertEqual(self.attempts(), list(enumerate(statuses, start=1)))
        self.assertEqual(sleep.call_count, 3)

    @patch("quant_bench.data.research_material.time")
    @patch("quant_bench.data.research_material.retrieve")
    def test_retries_share_task_deadline(self, get, clock):
        now = 100
        self.material.deadline = now + 64
        clock.monotonic.side_effect = lambda: now
        def advance(seconds):
            nonlocal now
            now += seconds
        clock.sleep.side_effect = advance
        def expire(source, query, cutoff, seconds):
            advance(seconds)
            return [], "timeout"
        get.side_effect = expire
        page = self.material.search("sh600036", source="akshare_reports")
        self.assertEqual([call.args[-1] for call in get.call_args_list], [60, 3])
        self.assertEqual(page["sources"], {"akshare_reports": "timeout"})
        self.assertEqual(self.attempts(), [(1, "timeout"), (2, "timeout")])
        clock.sleep.assert_called_once_with(1)

    @patch("quant_bench.data.research_material.time.sleep")
    @patch("quant_bench.data.research_material.retrieve")
    def test_only_requested_source_status_pairs_retry(self, get, sleep):
        for src, query, status in [("akshare_reports", "sh600036", "partial"),
                                   ("akshare_reports", "sh600036", "no_coverage"),
                                   ("akshare_news", "sh600036", "timeout"),
                                   ("duckduckgo", "earnings", "ok")]:
            with self.subTest(source=src, status=status):
                get.reset_mock()
                get.return_value = [], status
                self.assertEqual(self.material.search(query, source=src)["sources"], {src: status})
                get.assert_called_once()
        sleep.assert_not_called()

    @patch.object(web.OnlineSkill, "fetch")
    def test_report_transport_timeout_classification(self, fetch):
        wrapped = DataUnavailable("AKTools unavailable")
        wrapped.__cause__ = TimeoutError()
        fetch.side_effect = wrapped
        self.assertEqual(collect("akshare_reports", "sh600036", CUTOFF), ([], "timeout"))

    @patch.object(web.requests, "get")
    def test_duckduckgo_blocked_and_empty(self, http):
        for status, body, expected in [
            (202, b"", "blocked"), (429, b"", "blocked"), (200, b'<form id="challenge-form"/>', "blocked"),
            (200, b'<div class="no-results"></div>', "ok"), (200, b"unrecognized", "unavailable"),
        ]:
            with self.subTest(status=status, body=body):
                http.return_value = response(status, body)
                self.assertEqual(collect("duckduckgo", "earnings", CUTOFF), ([], expected))

    @patch.object(web, "public_html")
    @patch.object(web.requests, "get")
    def test_search_read_pins_publisher_text_and_checks_read_day(self, http, publisher):
        discovery = f'<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fresearch">{LIVE}</a>'
        http.return_value = response(body=discovery.encode())
        item = dict(headline="Historical title", articleBody="Historical earnings.", datePublished=STAMP)
        item["@type"] = "NewsArticle"
        publisher.return_value = f'<script type="application/ld+json">{json.dumps(item)}</script>'.encode()
        with patch("quant_bench.data.research_material.retrieve",
                   side_effect=lambda src, q, cut, seconds: collect(src, q, cut)):
            page = self.material.search("earnings", source="duckduckgo", as_of="2023-12-01")
            doc, = page["results"]
            publisher.return_value = b"changed"
            detail = self.material.read(doc["result_id"])
            with self.assertRaises(CandidateError):
                self.material.read(doc["result_id"], as_of="2023-11-30")
        self.assertEqual((detail["title"], detail["text"], detail["url"]), ("Historical title", "Historical earnings.", URL))
        self.assertNotIn(LIVE, json.dumps([page, detail]))
        self.assertEqual(page["cutoff"], "2023-11-30T23:59:59.999999+08:00")
        self.assertEqual(http.call_args.kwargs["params"]["df"], "1990-01-01..2023-11-30")
        publisher.assert_called_once_with(URL)

    def test_web_page_needs_publisher_date_and_eligible_revision(self):
        old = '<meta property="article:published_time" content="2023-11-30T22:00:00+08:00">'
        html = '<meta property="og:type" content="article"><meta property="og:title" content="Title"><article>Body</article>'
        cutoff = datetime.fromisoformat("2023-11-30T23:59:59.999999+08:00")
        for bad in ["", old.replace("2023-11-30", "2023-12-01"),
                    old.replace("2023-11-30T22:00:00+08:00", "2023-11-30"),
                    old + '<meta property="article:modified_time" content="2023-11-30T16:00:00Z">',
                    old + '<meta property="article:modified_time" content="unknown">']:
            self.assertIsNone(web.dated_article((html + bad).encode(), URL, cutoff))
        self.assertEqual(web.dated_article((html + old).encode(), URL, cutoff)["abstract"], "Body")

    @patch.object(web.OnlineSkill, "fetch")
    @patch.object(web.requests, "get")
    def test_report_uses_original_pdf_bytes_and_date(self, http, fetch):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        buffer = io.BytesIO()
        writer = PdfWriter()
        page = writer.add_blank_page(width=500, height=500)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        contents = DecodedStreamObject()
        contents.set_data(b"BT /F1 12 Tf 10 100 Td (Historical bank report) Tj ET")
        page.replace_contents(contents)
        writer.write(buffer)
        data = buffer.getvalue()
        url = "https://pdf.dfcfw.com/pdf/report.pdf"
        fetch.return_value = [{"日期": "2023-11-30", "报告PDF链接": url, "报告名称": "Bank report"},
                              {"日期": "2023-12-01", "报告PDF链接": url + "?future", "报告名称": LIVE}]
        r = MagicMock(status_code=200)
        r.__enter__.return_value = r
        r.iter_content.return_value = [data]
        http.return_value = r
        docs, status = collect("akshare_reports", "sh600036 bank", datetime.fromisoformat("2023-11-30T23:59:59.999999+08:00"))
        self.assertEqual(status, "ok")
        doc, = docs
        self.assertIn("Historical bank report", doc["abstract"])
        self.assertEqual((doc["title"], doc["version"]), ("Bank report", "sha256:" + hashlib.sha256(data).hexdigest()))
        http.assert_called_once_with(url, stream=True, timeout=web.TIMEOUT, allow_redirects=False)
        self.assertNotIn(LIVE, json.dumps(doc))

    @patch.object(web.OnlineSkill, "fetch")
    @patch.object(web.requests, "get")
    def test_news_uses_only_dated_akshare_fields(self, http, fetch):
        cutoff = datetime.fromisoformat("2023-11-30T23:59:59.999999+08:00")
        row = {"发布时间": "2023-11-30 23:59:59", "新闻链接": URL, "新闻标题": "Earnings", "新闻内容": "Annual earnings"}
        fetch.return_value = [row, dict(row, 发布时间="2023-12-01 00:00:00", 新闻标题=LIVE),
                              dict(row, 发布时间="invalid", 新闻标题=LIVE)]
        docs, status = collect("akshare_news", "sh600036 earnings", cutoff)
        self.assertEqual((status, [d["title"] for d in docs]), ("ok", ["Earnings"]))
        self.assertNotIn(LIVE, json.dumps(docs))
        http.assert_not_called()
        fetch.assert_called_once_with("stock_news_em", {"symbol": "600036"})
        with self.assertRaises(CandidateError):
            self.material.search("sh999999", source="akshare_news")

    @patch.object(web.socket, "getaddrinfo")
    @patch.object(web.urllib3, "PoolManager")
    def test_publisher_rejects_private_and_untrusted_schemes(self, pool, lookup):
        lookup.return_value = [(2, 1, 6, "", ("127.0.0.1", 443))]
        for url in ("file:///etc/hosts", "https://localhost/a", "https://example.org:8080/a", "https://user@example.org/a"):
            self.assertIsNone(web.public_html(url))
        pool.assert_not_called()
