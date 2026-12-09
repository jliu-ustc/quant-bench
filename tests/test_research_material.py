from test_benchmark import research_gateway
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from unittest.mock import MagicMock, Mock, patch

from pydantic import ValidationError
from quant_bench.contracts import CandidateError, Task
from quant_bench.data.online_sources import research_sources as sources
from quant_bench.data.online import research_guidance, retrieve
from quant_bench.runner import Run
from test_benchmark import TestSkill, sample

AT = "2023-12-01T00:00:00+00:00"
CUTOFF = datetime.fromisoformat(AT)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.task = Task.model_validate(dict(sample("factor").model_dump(), research_cutoff=AT,
                                             research_sources=["arxiv", "openreview"]))
        self.material = research_gateway(self.task)

    def test_guidance_lists_only_enabled_sources(self):
        text = research_guidance(("arxiv", "alternative_news_cctv"))
        self.assertIn("Optional research sources", text)
        self.assertIn("- arxiv: Research papers", text)
        self.assertIn("- alternative_news_cctv: CCTV evening news", text)
        self.assertNotIn("akshare_news", text)
        self.assertNotIn("github", text)

    def test_task_bounds_and_disabled_tools(self):
        for cutoff in ["2023-01-01T12:00", "2024-01-01T00:00:00+08:00"]:
            with self.assertRaises(ValidationError):
                Task.model_validate(dict(self.task.model_dump(), research_cutoff=cutoff))
        with tempfile.TemporaryDirectory() as tmp:
            run = Run(sample("factor"), TestSkill(), tmp)
            with self.assertRaises(CandidateError):
                run.dispatch("search_papers", {"query": "x"}, "disabled")
        for args in [dict(as_of="2023-12-01T00:00:01Z"), dict(as_of="2023-01-01T15:00:00"), dict(source="github")]:
            with self.assertRaises(CandidateError):
                self.material.search("query", **args)

    @patch("quant_bench.research.gateway.adapters.retrieve")
    def test_all_sources_use_the_previous_shanghai_calendar_day(self, worker):
        task = Task.model_validate(dict(self.task.model_dump(), research_cutoff=None,
                                        research_sources=["arxiv", "openreview",
                                                          "akshare_news", "akshare_reports"]))
        material = research_gateway(task)
        def batch(source, query, cutoff, seconds):
            self.assertEqual(cutoff.isoformat(), "2023-12-03T23:59:59.999999+08:00")
            version = {"arxiv":"2311.00001v1","openreview":"https://openreview.net/forum?id=abc@1"}.get(source,"old")
            row = dict(title="Visible", version=version, abstract="Sunday", source=source, url="https://example.org/")
            return [dict(row, available_at="2023-12-03T15:59:59.999999Z"),
                    dict(row, title="Hidden", available_at="2023-12-03T16:00:00Z"),
                    dict(row, title="Unknown time", available_at="2023-12-03T04:00:00"),
                    dict(row, title="Missing date")], "ok"
        worker.side_effect = batch
        for source in task.research_sources:
            with self.subTest(source=source):
                query = task.universe[0] if source.startswith("akshare_") else "query"
                page = material.search(query, source=source, as_of="2023-12-03T16:01:00Z")
                doc, = page["results"]
                self.assertEqual(doc["title"], "Visible")
                with self.assertRaises(CandidateError):
                    material.read(doc["result_id"], as_of="2023-12-03")
                self.assertEqual(material.read(doc["result_id"], as_of="2023-12-04")["text"], "Sunday")
        worker.side_effect = None
        worker.return_value = [], "ok"
        self.assertEqual(material.search("query", source="arxiv")["cutoff"], "2023-12-30T23:59:59.999999+08:00")

    @patch("quant_bench.research.gateway.adapters.retrieve")
    def test_version_filter_dedup_and_pages(self, mock):
        def batch(source, *args):
            if source == "openreview":
                return [], "timeout"
            items = [dict(source=source, title=f"First {i}", version=f"2311.{i:05d}v1", abstract="old", available_at="2023-11-30T15:59:59.999999Z")
                     for i in range(6)]
            return items + [dict(source=source, title="First 0", version="2311.00006v1", abstract="secret",
                                 available_at="2023-12-01T00:00:01Z")], "ok"
        mock.side_effect = batch
        first = self.material.search("First")
        second = self.material.search("First", offset=first["next_offset"])
        self.assertEqual(mock.call_count, 2)
        self.assertEqual([len(x["results"]) for x in (first, second)], [5, 1])
        self.assertEqual(first["sources"]["openreview"], "timeout")
        self.assertNotIn("secret", json.dumps([first, second]))
        handle = first["results"][0]["result_id"]
        self.assertEqual(self.material.read(handle)["text"], "old")
        mock.side_effect = None
        mock.return_value = ["p" * 5000, "ok"]
        self.assertEqual(self.material.read(handle, part="fulltext")["next_offset"], 4096)
        self.assertEqual(len(self.material.read(handle, 4096, "fulltext")["text"]), 904)
        self.assertEqual(mock.call_count, 3)
        other = research_gateway(self.task)
        for unknown in (handle, "https://arxiv.org/abs/latest"):
            with self.assertRaises(CandidateError):
                other.read(unknown)

    def test_openreview_login_is_explicit_and_scoped(self):
        import openreview
        from quant_bench.data.online_sources.search_papers_by_openreview import _openreview_clients, OpenReviewAuthError
        from quant_bench.data.online import child_env
        user, secret = "test-user", "test-secret"
        for env, outcome in [({}, "anonymous"), ({"OPENREVIEW_USER": user}, "auth_unavailable"),
                             ({"OPENREVIEW_USERNAME": user, "OPENREVIEW_PASS": secret}, "login"),
                             ({"OPENREVIEW_USER": user, "OPENREVIEW_PASSWORD": secret}, "login")]:
            with self.subTest(outcome=outcome), patch.dict(os.environ, env, clear=True), \
                 patch.object(openreview.api, "OpenReviewClient") as v2, patch.object(openreview, "Client") as v1:
                a,b = v2.return_value,v1.return_value
                a.headers,b.headers={"Authorization":"Bearer test"},{}
                self.assertEqual(child_env(), {})
                self.assertEqual(child_env("arxiv"), {})
                self.assertEqual(child_env("openreview"), env)
                if outcome == "auth_unavailable":
                    self.assertEqual(sources.collect("openreview", "test", CUTOFF), ([], "auth_unavailable"))
                else:
                    _openreview_clients()
                self.assertEqual(dict(os.environ), env)
                if outcome == "login":
                    args=a.login_user.call_args.kwargs
                    self.assertEqual((args["username"],args["password"]),(user,secret))
                    with self.assertRaises(OpenReviewAuthError): args["mfa_code_provider"]("totp")
                    self.assertEqual(b.headers,a.headers)
                    self.assertEqual(a.session.max_redirects,0)
                    a.login_user.side_effect = RuntimeError(secret)
                    self.assertEqual(sources.collect("openreview", "test", CUTOFF), ([], "auth_unavailable"))
                    a.search_notes.assert_not_called()
                else:
                    a.login_user.assert_not_called()

    def test_openreview_filters_before_matching_and_limiting(self):
        from types import SimpleNamespace
        venue="NeurIPS.cc/2023/Conference"
        ms=int(CUTOFF.timestamp()*1000)
        content=dict(title={"value":"PCA"}, abstract={"value":"Public text"}, authors={"value":["secret"], "readers":["authors"]}, venueid={"value":venue})
        row=dict(id="public",forum="public",replyto=None,content=content,readers=["everyone"],odate=ms,tmdate=ms)
        variants=[dict(readers=["authors"]), dict(nonreaders=["group"]),dict(tmdate=ms+1),dict(odate=None),
                  dict(content=dict(content,abstract={"value":"secret", "readers":["authors"]})),dict(replyto="paper"),
                  dict(content=dict(content,venueid={"value":"other"})),{}]
        v2,v1=Mock(),Mock();v2.search_notes.return_value=[SimpleNamespace(**dict(row,**v)) for v in variants]
        v1.search_notes.return_value=[]
        v2.get_note.return_value=SimpleNamespace(**row)
        with patch("quant_bench.data.online_sources.search_papers_by_openreview._openreview_clients", return_value=(v2,v1)):
            docs,status=sources.collect("openreview","PCA",CUTOFF)
            self.assertEqual(status,"ok"); self.assertEqual(len(docs),1)
            self.assertEqual((docs[0]["abstract"],docs[0]["authors"]),("Public text",[]))
            self.assertNotIn("secret",json.dumps(docs))
            v2.get_note.assert_called_once_with("public")
            for fields in [dict(readers=["authors"]), dict(tmdate=ms+1),
                           dict(content=dict(content, abstract={"value":"secret","readers":["authors"]}))]:
                v2.get_note.return_value=SimpleNamespace(**dict(row,**fields))
                self.assertEqual(sources.collect("openreview","PCA",CUTOFF),([],"ok"))
            v2.get_note.return_value=SimpleNamespace(**row)
            v1.search_notes.side_effect=RuntimeError("source offline")
            self.assertEqual(sources.collect("openreview","PCA",CUTOFF)[1],"partial")
            v2.search_notes.side_effect=RuntimeError("source offline")
            self.assertEqual(sources.collect("openreview","PCA",CUTOFF),([],"unavailable"))

    def test_openreview_requires_public_and_version_time(self):
        ms = int(CUTOFF.timestamp()*1000)
        row = dict(public=True, online_ms=ms, modified_ms=ms, title="Momentum", abstract="old",
                   authors=[], url="https://openreview.net/forum?id=abc")
        self.assertEqual(sources.openreview_record(row, CUTOFF)["abstract"], "old")
        for fields in [dict(online_ms=ms+1), dict(modified_ms=ms+1), dict(public=False), dict(online_ms=None)]:
            self.assertIsNone(sources.openreview_record(dict(row, **fields), CUTOFF))

    @patch.object(sources, "announced")
    @patch.object(sources, "fetch")
    def test_arxiv_needs_announcement_and_exact_version(self, fetch, listing):
        doc = b"""<h1 class="title"><span class="descriptor">Title:</span>Early</h1>
        <span class="primary-subject">Finance (q-fin.PM)</span><blockquote class="abstract">Original</blockquote>
        <div class="submission-history"><strong>[v1]</strong><strong><a>[v2]</a></strong></div>"""
        fetch.return_value = Mock(url="https://arxiv.org/abs/2301.00001v1", content=doc)
        listing.return_value = {"/abs/2301.00001"}
        found = sources.arxiv_record("2301.00001", CUTOFF)
        self.assertEqual((found["title"], found["version"]), ("Early","2301.00001v1"))
        self.assertIsNone(sources.arxiv_record("2312.00001", CUTOFF))
        listing.return_value = set()
        self.assertIsNone(sources.arxiv_record("2301.00001", CUTOFF))
        listing.return_value = {"/abs/2301.00001"}
        fetch.return_value.content = doc.replace(b"<strong>[v1]", b"<strong><a>[v1]</a>")
        self.assertIsNone(sources.arxiv_record("2301.00001", CUTOFF))

    @patch.object(sources, "arxiv_record")
    def test_semantic_scholar_only_locates_candidates(self, verify):
        row = dict(title="Future", abstract="secret", citation_count=100, arxiv_id="2301.00001")
        verify.return_value = dict(version="2301.00001v1", available_at=AT, title="Old", abstract="historical")
        with patch.dict(sources.PAPERS, semantic_scholar=Mock(return_value=[row])):
            docs, _ = sources.collect("semantic_scholar", "old", CUTOFF)
            self.assertEqual(docs[0]["title"], "Old")
            self.assertNotIn("citation_count", docs[0])
            self.assertEqual(sources.collect("semantic_scholar", "secret", CUTOFF)[0], [])

    @patch("quant_bench.data.online_sources.research_sources.requests.get")
    @patch.object(sources, "fetch")
    def test_github_uses_archived_public_sha(self, fetch, http):
        snapshot, commit = "1" * 40, "2" * 40
        origin = "https://github.com/owner/repo"
        visit = dict(origin=origin, date=AT, status="full", snapshot=snapshot)
        future = dict(visit, date="2023-12-02T00:00:00Z", snapshot="3" * 40)
        replies = [
            Mock(**{"json.return_value": [future, visit]}),
            Mock(**{"json.return_value": {"branches": {"HEAD": {"target_type":"alias","target":"refs/heads/main"}}}}),
            Mock(**{"json.return_value": {"branches": {"refs/heads/main": {"target_type":"revision","target":commit}}}}),
        ]
        fetch.side_effect = replies
        response = MagicMock(status_code=200)
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"historical code"]
        http.return_value = response
        doc, = sources.github_record("owner/repo file.py", CUTOFF)
        self.assertEqual((doc["abstract"], doc["version"], doc["evidence"]), ("historical code", commit, snapshot))
        self.assertIn(snapshot, fetch.call_args_list[1].args[0])
        self.assertEqual(http.call_args.args[0], f"https://raw.githubusercontent.com/owner/repo/{commit}/file.py")
        fetch.side_effect = replies
        other, = sources.github_record("owner/repo other.py", CUTOFF)
        from quant_bench.data.snapshot.corpus import CorpusWriter, LocalResearchStore
        from contextlib import closing
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder)/"code.sqlite"
            with CorpusWriter(db) as writer:
                for entry in (doc, other):
                    writer.upsert_document(**entry)
                self.assertEqual(writer.finalize()["github"], 2)
            with closing(LocalResearchStore(db)) as store:
                for file in ("file.py", "other.py"):
                    rows, status = store.search_source("github", f"owner/repo {file}", CUTOFF)
                    self.assertEqual((status,rows[0]["title"]), ("ok",f"owner/repo/{file}"))
        fetch.side_effect = [Mock(**{"json.return_value": [future]})]
        self.assertEqual(sources.github_record("owner/repo file.py", CUTOFF), [])
        self.assertEqual(http.call_count, 2)

    @patch("subprocess.run", return_value=Mock(stdout='[[], "ok"]'))
    def test_research_proxy_is_local_and_preserves_worker_env(self, worker):
        parent = {"HTTPS_PROXY": "http://shell.invalid", "SEMANTIC_SCHOLAR_API_KEY": "test-key"}
        cfg = dict(http_proxy="http://data.invalid", https_proxy="http://data.invalid", no_proxy="localhost")
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, 'prefix', tmp), patch.dict(os.environ, parent, clear=True):
            retrieve("arxiv", "query", CUTOFF, 1)
            self.assertEqual(worker.call_args.kwargs['env'], parent)
            path = Path(tmp) / "etc/quant-bench/aktools-proxy.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(cfg))
            for source in ("arxiv", "cninfo_announcements", "arxiv_pdf", "cninfo_pdf", "akshare_reports"):
                retrieve(source, "q", CUTOFF, 1)
                env = worker.call_args.kwargs['env']
                for key, value in cfg.items():
                    self.assertEqual((env[key], env[key.upper()]), (value, value))
                self.assertEqual(env['SEMANTIC_SCHOLAR_API_KEY'], 'test-key')
            self.assertEqual(dict(os.environ), parent)

    @patch("subprocess.run", side_effect=subprocess.TimeoutExpired("source", 1))
    def test_source_timeout(self, worker):
        self.assertEqual(retrieve("arxiv", "q", CUTOFF, 1), ([], "timeout"))
