import os
import socket
import sqlite3
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq
import requests

from quant_bench.harbor import session as cli
from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.snapshot.build import build_snapshot
from quant_bench.data.snapshot import (
    LocalSnapshotSkill,
    LocalSnapshotStore,
    materialize_cutoff_view,
)
from quant_bench.data.snapshot.corpus import CorpusWriter
from quant_bench.data.snapshot.schema import FileEntry, atomic_write_json, compute_snapshot_sha256, sha256_file
from quant_bench.runner import Run
from test_benchmark import sample
from test_snapshot_store import SyntheticBaoStockClient


class SnapshotIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = sample("factor").model_copy(
            update={
                "universe": ["sh600000", "sh600036", "sz000001"],
                "train": (date(2024, 1, 2), date(2024, 6, 28)),
                "validation": (date(2024, 7, 1), date(2024, 9, 30)),
                "test": (date(2024, 10, 8), date(2024, 12, 31)),
                "research_sources": ("arxiv", "cninfo_announcements"),
            }
        )
        self.snap_dir = self.root / "snap-full"
        build_snapshot(
            output_dir=self.snap_dir,
            universe_spec=",".join(self.task.universe),
            start_date=date(2023, 12, 1),
            end_date=date(2024, 12, 31),
            bs_client=SyntheticBaoStockClient(),
            workers=1,
            with_corpus=False,
        )
        # Seed pre-cutoff and post-cutoff research documents and refresh manifest
        db_path = self.snap_dir / "research" / "research_corpus.sqlite"
        with CorpusWriter(db_path) as w:
            w.upsert_document(
                source="arxiv",
                title="Pre-cutoff Momentum Factor",
                abstract="Momentum works in A-shares.",
                version="2405.00001v1",
                url="https://arxiv.org/abs/2405.00001v1",
                available_at="2024-06-01T00:00:00+00:00",
            )
            w.upsert_document(
                source="arxiv",
                title="Post-cutoff Future Factor",
                abstract="Momentum works in late 2024.",
                version="2409.00001v1",
                url="https://arxiv.org/abs/2409.00001v1",
                available_at="2024-09-15T00:00:00+00:00",
            )
            counts = w.finalize()
        manifest_path = self.snap_dir / "manifest.json"
        import json

        m = json.loads(manifest_path.read_text())
        m["files"]["research/research_corpus.sqlite"] = FileEntry(
            sha256=sha256_file(db_path), bytes=db_path.stat().st_size, rows=sum(counts.values())
        ).model_dump(mode="json")
        m["coverage"]["research_sources"] = sorted(counts.keys())
        m["coverage"]["research_docs_count"] = sum(counts.values())
        m["snapshot_sha256"] = compute_snapshot_sha256(m["files"])
        atomic_write_json(manifest_path, m)

    def test_external_research_is_optional_and_respects_the_training_cutoff(self):
        import json

        corpus = self.root / "separate.sqlite"
        rel = "research/research_corpus.sqlite"
        (self.snap_dir / rel).rename(corpus)
        path = self.snap_dir / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["files"].pop(rel)
        manifest["coverage"].update(research_sources=[], research_docs_count=0)
        manifest["snapshot_sha256"] = compute_snapshot_sha256(manifest["files"])
        atomic_write_json(path, manifest)
        for external, titles in [(None, []), ({}, []), (corpus, ["Pre-cutoff Momentum Factor"]),
                                 ({"papers": corpus}, ["Pre-cutoff Momentum Factor"]), ({"news": corpus}, [])]:
            with LocalSnapshotStore(self.snap_dir, research_corpus=external) as store:
                run = Run(self.task, LocalSnapshotSkill(store), self.root / "runs", snapshot_store=store)
                try:
                    reply = run.dispatch("search_papers", {"query": "Momentum", "source": "arxiv"}, "r")
                    self.assertEqual([r["title"] for r in reply["results"]], titles)
                    if external is None:
                        self.assertEqual(reply["sources"]["arxiv"], "offline_miss")
                finally:
                    run.close()
        with self.assertRaises(DataUnavailable):
            LocalSnapshotStore(self.snap_dir, research_corpus=self.root / "missing.sqlite")

    def test_explicit_empty_catalog_does_not_use_bundled_papers(self):
        with LocalSnapshotStore(self.snap_dir, research_corpus={}) as store:
            run = Run(self.task, LocalSnapshotSkill(store), self.root / "runs", snapshot_store=store)
            self.addCleanup(run.close)
            reply = run.dispatch("search_papers", {"query": "Momentum", "source": "arxiv"}, "r")
            self.assertEqual(reply["results"], [])
            self.assertEqual(reply["sources"]["arxiv"], "offline_miss")

    def test_gateway_training_bounds_and_restricted_result_handles(self):
        with LocalSnapshotStore(self.snap_dir) as store:
            run = Run(self.task, LocalSnapshotSkill(store), self.root / "runs", snapshot_store=store)
            self.addCleanup(run.close)
            self.assertFalse(set(run.research_tools) & {
                "get_data", "describe_interface", "search_interfaces", "search_research", "read_research",
                "browse_code",
            })
            params = dict(symbol="sh600000", start="2024-06-27", end="2024-06-28", columns=["close"], limit=1)
            page = run.dispatch("get_market_bars", params, "end")
            self.assertEqual(page["total_rows"], 2)
            self.assertEqual(page["next_offset"], 1)
            self.assertEqual(page["cutoff_date"], "2024-06-28")
            result_id = page["result_id"]
            self.assertEqual(run.gateway.aggregate_result(result_id, "close", "count")["value"], 2)
            with self.assertRaises(CandidateError):
                run.gateway.aggregate_result(result_id, "open", "mean")
            for i, change in enumerate([{"start": "2023-12-29"}, {"end": "2024-07-01"}, {"symbol": "sh600519"},
                                        {"price_mode": "raw"}, {"columns": ["amount"]}, {"market": "us"}]):
                with self.subTest(change=change), self.assertRaises(CandidateError):
                    run.dispatch("get_market_bars", {**params, **change}, str(i))
            with self.assertRaises(CandidateError):
                run.gateway.get_trading_calendar("2023-12-29", "2024-01-03")
            reply = run.dispatch("search_papers", {"query": "Momentum"}, "papers")
            self.assertEqual(reply["cutoff"][:10], "2024-06-27")

    def test_optional_external_papers_reuse_cache_and_keep_prices_frozen(self):
        cache = self.root / "research-cache.sqlite"
        with LocalSnapshotStore(self.snap_dir) as store:
            for online in (True, False):
                run = Run(self.task, LocalSnapshotSkill(store), self.root / str(online), snapshot_store=store,
                          research_online=online, research_cache=cache)
                try:
                    doc = dict(title="Uncached topic", source="arxiv", abstract="Published",
                               version="2301.00002v1", available_at="2023-02-01T00:00:00Z")
                    with patch.object(run.gateway.adapter, "fetch_search", return_value=([doc], "ok")) as fetch, \
                            patch.object(run.gateway.market.adapter, "fetch_bars", side_effect=AssertionError("network")):
                        response = run.dispatch("search_papers", {"query": "unknownword", "source": "arxiv"}, "p")
                        self.assertEqual(fetch.call_count, int(online))
                        self.assertEqual(response["results"][0]["title"], doc["title"])
                        bars = run.gateway.get_market_bars("sh600000", "2024-06-22", "2024-06-23")
                        self.assertEqual((bars["origin"], bars["total_rows"]), ("snapshot", 0))
                finally:
                    run.close()

    def test_materialize_cutoff_view_physically_eliminates_future_data(self):
        view_dir = self.root / "view-2024-06-30"
        cutoff = date(2024, 6, 30)
        audit = materialize_cutoff_view(self.snap_dir, view_dir, cutoff)
        self.assertEqual(audit["kind"], "cutoff_view")
        self.assertEqual(audit["cutoff_date"], "2024-06-30")

        # 1. Parquet daily rows strictly <= cutoff
        daily = pq.read_table(view_dir / "market" / "market_daily.parquet").to_pandas()
        self.assertLessEqual(pd.to_datetime(daily["date"]).max().date(), cutoff)

        # 2. No corporate actions in v2, and no suspensions beyond the cutoff.
        self.assertFalse((view_dir / "market" / "corporate_actions.parquet").exists())
        susp = pq.read_table(view_dir / "market" / "suspensions.parquet").to_pandas()
        self.assertEqual(len(susp), 0)

        # 3. Membership end_date clamped to cutoff (no leakage of future exit date)
        mem = pq.read_table(view_dir / "market" / "universe_membership.parquet").to_pandas()
        self.assertLessEqual(pd.to_datetime(mem["end_date"]).max().date(), cutoff)

        # 4. Research corpus physically contains ONLY pre-cutoff document
        conn = sqlite3.connect(f"file:{view_dir / 'research/research_corpus.sqlite'}?mode=ro", uri=True)
        try:
            titles = [r[0] for r in conn.execute("SELECT title FROM documents").fetchall()]
        finally:
            conn.close()
        self.assertEqual(titles, ["Pre-cutoff Momentum Factor"])

        # 6. Trying to query past cutoff on view store fails loudly
        with LocalSnapshotStore(view_dir, verify_hashes=True) as view_store:
            with self.assertRaises(DataUnavailable):
                view_store.query_bars("sh600000", date(2024, 6, 1), date(2024, 7, 15), ["close"])

    def test_zero_network_runtime_guarantee(self):
        def forbid(*args, **kwargs):
            raise AssertionError("network egress or subprocess forbidden in offline snapshot mode")

        with LocalSnapshotStore(self.snap_dir, verify_hashes=True) as store:
            with (
                patch.object(socket, "socket", side_effect=forbid),
                patch.object(requests, "request", side_effect=forbid),
                patch.object(subprocess, "run", side_effect=forbid),
            ):
                run = Run(self.task, LocalSnapshotSkill(store), self.root / "offline-runs", snapshot_store=store)
                try:
                    bars = run.dispatch("get_market_bars", {"symbol": "sh600000", "start": "2024-01-02", "end": "2024-02-01", "columns": ["close"]}, "q1")
                    self.assertGreater(bars["total_rows"], 10)
                    search = run.dispatch("search_papers", {"query": "Momentum", "source": "arxiv"}, "r1")
                    self.assertEqual([r["title"] for r in search["results"]], ["Pre-cutoff Momentum Factor"])
                    rid = search["results"][0]["result_id"]
                    page = run.dispatch("read_document", {"result_id": rid}, "r2")
                    self.assertIn("Momentum works", page["text"])
                    trial = run.dispatch("trial", {"source": "Ref($close, 1) / $close - 1"}, "t1")
                    self.assertEqual(trial["status"], "ok")
                    run.dispatch("submit_final", {"candidate": 1}, "f1")
                    res = run.finish("completed")
                    self.assertEqual(res["status"], "submitted")
                    self.assertGreater(run.score(run.final, "test")["valid_days"], 0)
                    self.assertEqual(res["data_mode"], "snapshot")
                finally:
                    run.close()

    def test_snapshot_mode_never_silently_falls_back_to_online(self):
        args = SimpleNamespace(snapshot=None, online=False, data_mode="snapshot", no_verify_snapshot=False)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(DataUnavailable):
                from quant_bench.harbor.session import open_market_backend
                with open_market_backend(args):
                    pass


if __name__ == "__main__":
    unittest.main()
