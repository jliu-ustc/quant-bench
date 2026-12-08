from test_benchmark import research_gateway
import gzip
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from io import BytesIO
from itertools import count
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch
from zipfile import ZipFile

import yaml

from quant_bench.contracts import CandidateError, Task
from quant_bench.data.papers import arxiv, mineru
from quant_bench.data.papers import paper_library as lib
from quant_bench.data.snapshot.corpus import (
    CorpusWriter,
    LocalResearchStore,
)

OLD = "cond-mat/9705075"
NEW = "2505.15155"
ROOT = Path(__file__).resolve().parents[1]


def abstract(key):
    return f"""<title>[{key}v1] Study</title><h1 class="title"><span class="descriptor">Title:</span>Study</h1>
      <blockquote class="abstract">A study</blockquote><div class="authors"><a>A. Writer</a></div>
      <div class="submission-history"><strong>[v1]</strong><strong><a>[v2]</a></strong></div>""".encode()


def article():
    return (
        """<nav>Website navigation</nav><article><h1>Paper</h1><section><h2>Signals</h2>
        <math alttext="x^2"></math><table class="ltx_tabular"><tr><th>A</th><th>B</th></tr>
        <tr><td>1</td><td>42</td></tr></table><figcaption>Figure one</figcaption>
        <p>bodyonlyneedle """
        + "risk " * 1000
        + """</p></section><li>Reference 1</li></article>"""
    ).encode()


class PaperTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "arxiv"
        self.root.mkdir()
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        (self.root / "inventory.csv").write_text(
            f"arXiv编号,初版提交日UTC,首个命中核心分类\n{OLD},1997-05-08,q-fin.ST\n{NEW},2025-05-21,extra\n"
        )
        lib.prepare(self.db, self.root)

    def test_version_and_visibility(self):
        info = arxiv.metadata(abstract(OLD), OLD)
        self.assertEqual(info["version"], OLD + "v1")
        self.assertEqual(info["authors"], ["A. Writer"])
        self.assertTrue(info["available_at"].startswith("1997-06-01"))
        self.assertEqual(arxiv.visible_from("2312.01234"), "2024-01-01T00:00:00-05:00")
        self.assertTrue(arxiv.visible_from("2401.06139").startswith("2024-02-01"))
        with self.assertRaises(ValueError):
            arxiv.metadata(abstract(OLD).replace(b"v1", b"v2"), OLD)

    def test_html_math_table_and_cache(self):
        a = arxiv.Archive(self.root)
        a.request = Mock(side_effect=[abstract(OLD), article()])
        self.assertEqual(a.fetch(OLD, 1997)[0], "html")
        self.assertEqual(a.fetch(OLD, 1997)[0], "html")
        self.assertEqual(a.request.call_count, 2)
        text = arxiv.file_path(self.root, OLD, 1997, ".md").read_text()
        for s in ["$x^2$", "| 1 | 42 |", "## Signals", "Reference 1", "Figure one"]:
            self.assertIn(s, text)
        self.assertNotIn("Website navigation", text)
        with self.assertRaises(ValueError):
            arxiv.html_markdown(article().replace(b"alttext", b"badtex"), OLD)

    def test_bad_or_missing_html_goes_to_pdf(self):
        for key, html in [(OLD, None), (NEW, b"<body>empty</body>")]:
            a = arxiv.Archive(self.root)
            a.request = Mock(side_effect=[abstract(key), html, b"%PDF-1.4\n%%EOF"])
            self.assertEqual(a.fetch(key, 2020)[0], "pdf")
            self.assertEqual(a.fetch(key, 2020)[0], "pdf")
            self.assertEqual(a.request.call_count, 3)

    def test_backoff_and_redirect(self):
        a = arxiv.Archive(self.root)
        a.session.get = Mock(
            side_effect=[
                Mock(status_code=429, headers={"Retry-After": "9"}, content=b""),
                Mock(status_code=200, content=b"ok"),
                Mock(status_code=302, content=b""),
            ]
        )
        clock = [100]

        def sleep(seconds):
            clock[0] += seconds

        with (
            patch.object(arxiv.time, "sleep", sleep),
            patch.object(arxiv.time, "monotonic", lambda: clock[0]),
        ):
            self.assertEqual(a.request("abs", NEW), b"ok")
            self.assertEqual(clock[0], 109)
            with self.assertRaises(ValueError):
                a.request("pdf", OLD)
            self.assertEqual(clock[0], 112)

    def test_pdf_domain_and_independent_start_intervals(self):
        a = arxiv.Archive(self.root)
        starts = []
        clock = [100]

        def sleep(seconds):
            clock[0] += seconds

        def get(url, **kwargs):
            starts.append((clock[0], url))
            self.assertFalse(kwargs["allow_redirects"])
            return Mock(status_code=200, content=b"ok")

        a.session.get = get
        with (
            patch.object(arxiv.time, "monotonic", lambda: clock[0]),
            patch.object(arxiv.time, "sleep", sleep),
        ):
            for kind in ["pdf", "abs", "html", "pdf"]:
                a.request(kind, OLD)
        self.assertEqual(
            starts,
            [
                (100, "https://arxiv.org/pdf/cond-mat/9705075v1"),
                (103, "https://export.arxiv.org/abs/cond-mat/9705075v1"),
                (106, "https://export.arxiv.org/html/cond-mat/9705075v1"),
                (115, "https://arxiv.org/pdf/cond-mat/9705075v1"),
            ],
        )

    def test_four_simultaneous_transfers_with_isolated_sessions(self):
        a = arxiv.Archive(self.root)
        barrier = Barrier(4, timeout=3)

        def transfer(key):
            session = a.session

            def get(*args, **kwargs):
                barrier.wait()
                return Mock(status_code=200, content=b"ok")

            session.get = get
            self.assertEqual(a.request("html", key), b"ok")
            return session

        self.assertEqual(lib.DOWNLOAD_WORKERS, 4)
        with patch.object(arxiv.time, "monotonic", side_effect=count(20, 20)), ThreadPoolExecutor(4) as pool:
            self.assertEqual(len(set(pool.map(transfer, range(4)))), 4)

    def test_status_uses_recent_completions_after_restart(self):
        with self.db:
            self.db.execute("UPDATE run SET started=100")
            self.db.execute("UPDATE papers SET state='html',updated=1900 WHERE id=?", (OLD,))
        with patch.object(lib.time, "time", return_value=2000):
            data = lib.stats(self.db)
        self.assertEqual(data["recent_papers_per_hour"], 6)
        self.assertEqual(data["eta_hours"], 0.17)

    def test_resume_preserves_batch_and_reads_markdown(self):
        key = OLD
        with self.db:
            lib._save(self.db, key, "remote", "no HTML", "batch")
            lib._save(self.db, NEW, "html", "")
        lib.prepare(self.db, self.root)
        out = BytesIO()
        with ZipFile(out, "w") as z:
            z.writestr("full.md", "beta " * 100)
        entry = {"state": "done", "full_zip_url": "https://cdn.test/result"}
        with (
            patch.object(mineru, "reserve") as reserve,
            patch.object(mineru, "poll", return_value={"cond-mat_9705075v1": entry}) as poll,
            patch.object(mineru, "_request", return_value=Mock(content=out.getvalue())),
        ):
            lib.collect(self.db, self.root, True, "token")
        poll.assert_called_once_with("token", "batch")
        reserve.assert_not_called()
        self.assertEqual(lib.stats(self.db)["mineru"], 1)
        self.assertIn("beta", arxiv.file_path(self.root, OLD, 1997, ".md").read_text())

    def test_inflight_cap_counts_papers_and_resumes_old_batches(self):
        old = [(f"old{i}", f"batch{i % 4}") for i in range(33)]
        with self.db:
            self.db.execute("DELETE FROM papers")
            self.db.executemany(
                "INSERT INTO papers(id,year,pilot,state,batch,attempts) VALUES(?,2023,0,'remote',?,1)",
                old,
            )
            self.db.executemany(
                "INSERT INTO papers(id,year,pilot,state) VALUES(?,2025,0,'pdf')",
                [(f"new{i}",) for i in range(250)],
            )

        batches = {}
        def reserve(token, files):
            batch = f"newbatch{len(batches)}"
            batches[batch] = [path.stem for path in files]
            return batch, ["https://upload.test"] * len(files)

        def poll(token, batch):
            keys = batches[batch] if batch in batches else [k + "v1" for k, b in old if b == batch]
            return {k: {"state": "running"} for k in keys}

        class EndCycle(Exception):
            pass

        with (
            patch.object(mineru, "poll", side_effect=poll) as polling,
            patch.object(mineru, "reserve", side_effect=reserve),
            patch.object(mineru, "upload", return_value=[]),
            patch.object(lib.time, "sleep", side_effect=EndCycle),
        ):
            with self.assertRaises(EndCycle):
                lib.collect(self.db, self.root, False, "token")
            self.assertEqual([len(keys) for keys in batches.values()], [50, 50, 50, 17])
            self.assertEqual({c.args[1] for c in polling.call_args_list}, {b for _, b in old})
            self.assertEqual(lib.stats(self.db)["remote"], 200)
            with self.db:
                lib._save(self.db, "new0", "mineru", "", "newbatch0")
            with self.assertRaises(EndCycle):
                lib.collect(self.db, self.root, False, "token")
            self.assertEqual(batches["newbatch4"], ["new167v1"])
            self.assertEqual(lib.stats(self.db)["remote"], 200)
            self.assertEqual(self.db.execute(
                "SELECT id,batch FROM papers WHERE id LIKE 'old%' AND state='remote' AND attempts=1 ORDER BY rowid"
            ).fetchall(), old)
            self.assertTrue(all(k.startswith("new") for keys in batches.values() for k in keys))

    def test_auth_failure_preserves_pending_pdf(self):
        with self.db:
            lib._save(self.db, OLD, "pdf", "no HTML")
            lib._save(self.db, NEW, "html", "")
        with patch.object(mineru.requests, "request", return_value=Mock(status_code=401)):
            with self.assertRaises(mineru.AuthorizationError):
                lib.collect(self.db, self.root, True, "expired")
        self.assertEqual(lib.stats(self.db)["waiting_pdf"], 1)

    def test_publication_and_config(self):
        base = self.root.parent / "old.sqlite"
        with CorpusWriter(base) as w:
            for source in ["arxiv", "akshare_news", "openreview"]:
                w.upsert_document(
                    source=source,
                    title="Old",
                    abstract="old",
                    version="old",
                    url="https://example.org",
                    available_at="2020-01-01T00:00:00Z",
                )
            w.finalize()
        for key, year, method in [(OLD, 1997, "html"), (NEW, 2025, "mineru")]:
            arxiv.write_file(
                arxiv.file_path(self.root, key, year, ".abs.html.gz"), gzip.compress(abstract(key))
            )
            arxiv.write_file(
                arxiv.file_path(self.root, key, year, ".md"), arxiv.html_markdown(article(), key).encode()
            )
            with self.db:
                lib._save(self.db, key, method, "")
        lib.verify_pilot(self.db, self.root)
        stage, target = lib.freeze(self.db, self.root, base)
        with closing(LocalResearchStore(stage)) as store:
            self.assertEqual(store.document_count(), 3)
            self.assertEqual(store.available_sources(), ["arxiv", "openreview"])
            self.assertEqual(target, self.root.parent / "papers/v2.0.sqlite")
            self.check_tasks(store, OLD)
            t = datetime.fromisoformat("2024-03-01T00:00:00Z")
            self.assertEqual(
                [r["version"] for r in store.search_source("arxiv", "bodyonlyneedle", t)[0]], [OLD + "v1"]
            )
            self.assertFalse(store.search_source("arxiv", OLD + "v2", t)[0])
            self.assertFalse(store.search_source("arxiv", NEW, t)[0])
        with closing(LocalResearchStore(base)) as store:
            self.assertEqual(store.document_count(), 3)
            self.assertIn("akshare_news", store.available_sources())
        config = self.root.parent / "run.yaml"
        config.write_text("research:\n  papers: old.sqlite  # keep\n  news: news.sqlite\nunrelated: retained\n")
        stage.replace(target)
        lib.activate(config, base, target)
        self.assertEqual(
            yaml.safe_load(config.read_text()), {"research": {"papers": str(target), "news": "news.sqlite"}, "unrelated": "retained"}
        )
        self.assertIn("# keep", config.read_text())
        self.assertEqual(lib.next_release(self.root).name, "v2.1.sqlite")
        with self.assertRaises(RuntimeError):
            lib.activate(config, base, target)
        config.write_text("research: {papers: null, news: null}\n")
        lib.activate(config, None, target)
        self.assertEqual(yaml.safe_load(config.read_text())["research"]["papers"], str(target))

    def check_tasks(self, store, key):
        with patch("requests.sessions.Session.request", side_effect=AssertionError("online request")):
            for kind in ("portfolio", "factor", "prediction"):
                # This is a corpus access test. Price-only tasks deliberately disable search.
                task = Task.load(ROOT / "tests/fixtures/daily" / kind / "fixture.yaml")
                self.assertIn("arxiv", task.research_sources)
                materials = research_gateway(task, store)
                docs = materials.search("arXiv:" + key + "v1", source="arxiv")["results"]
                self.assertEqual(len(docs), 1)
                handle = docs[0]["result_id"]
                first = materials.read(handle, part="fulltext")
                self.assertIn(first["parser"], ("html", "mineru"))
                self.assertGreater(len(first["text"]), 100)
                if first["next_offset"]:
                    self.assertTrue(
                        materials.read(handle, part="fulltext", offset=first["next_offset"])["text"]
                    )
                with self.assertRaises(CandidateError):
                    materials.read(handle, part="fulltext", as_of="1996-12-01")

    def test_candidate_if_present(self):
        path = os.getenv("QUANT_BENCH_PAPERS_CANDIDATE")
        if path:
            with closing(LocalResearchStore(path)) as store:
                for parser in ("html", "mineru"):
                    row = store._conn.execute(
                        """SELECT version FROM documents
                        WHERE source='arxiv' AND parser=? AND available_at<'2024-01-01'
                        ORDER BY version LIMIT 1""",
                        (parser,),
                    ).fetchone()
                    self.assertIsNotNone(row)
                    self.check_tasks(store, row[0][:-2])
