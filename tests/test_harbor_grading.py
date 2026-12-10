"""A submission survives a failed verifier and a retry replaces that trial's reward."""
from datetime import date
from importlib.util import find_spec
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from quant_bench.contracts import Task
from quant_bench.grading import evaluator_digest, grade_trial
from quant_bench.harbor import load_json, store_json
from quant_bench.harbor.matrix import freeze
from quant_bench.research.runtime import bundle_digest
from quant_bench.run_config import resource_root
from quant_bench.walk_forward import expand


class HarborGradingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.task = expand(Task.load(resource_root() / "tasks/factor/factor_large_cap_daily/task.yaml"))[0]
        frozen = self.root / "tasks" / self.task.id
        freeze(self.task, frozen)
        group = {"tasks": [self.task.id], "methods": ["fixed"], "repeats": 1, "budget": {}}
        record = {"snapshots": {"s": {"path": "/market", "sha256": "fixed", "cutoff_date": None}},
                  "tasks": {self.task.id: {"sha256": bundle_digest(frozen), "rules": evaluator_digest(self.task), "snapshot": "s"}},
                  "groups": {"group-001": group}}
        store_json(self.root / "experiment.json", record)
        self.trial = self.root / "group-001/attempt"
        self.trial.mkdir(parents=True)
        store_json(self.trial / "config.json", {"task": {"path": str(frozen)}, "agent": {"kwargs": {"profile": "fixed"}}})

    def submit(self):
        submission = self.trial / "submission"
        submission.mkdir()
        store_json(submission / "factor.json", {"source": "$close"})
        folder = self.trial / "quantbench"
        folder.mkdir()
        store_json(folder / "execution.json", {"submission_sha256": bundle_digest(submission)})
        return submission

    def test_retry_same_answer_and_aggregate_once(self):
        answer = self.submit()
        digest = bundle_digest(answer)
        with patch("quant_bench.grading.LocalSnapshotStore", side_effect=OSError("storage offline")):
            self.assertEqual(grade_trial(self.trial)["status"], "infrastructure_failure")
        with patch("quant_bench.grading.LocalSnapshotStore") as store, patch("quant_bench.grading.FrozenPredictionSession"), patch("quant_bench.grading.score") as score:
            store.return_value.__enter__.return_value = Mock(snapshot_sha256="fixed", snapshot_id="sample", max_cutoff_date=None)
            score.return_value = {self.task.primary_metric: 0.12}
            for _ in range(2):
                self.assertEqual(grade_trial(self.trial)["status"], "scored")
            self.assertEqual(score.call_count, 2)
        self.assertEqual(bundle_digest(answer), digest)
        self.assertEqual(load_json(self.trial / "verifier/reward.json")["score"], 0.12)
        rows = load_json(self.root / "summary.json")["scores"]
        self.assertEqual([(r["valid"], r["total"]) for r in rows], [(1, 1)])

    @unittest.skipUnless(shutil.which("harbor") or find_spec("harbor"), "requires Harbor")
    def test_failed_retry_retains_the_published_score_in_both_systems(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import sys
        from quant_bench.cli import main

        self.submit()
        task_path = load_json(self.trial / "config.json")["task"]["path"]
        native = dict(task_name=self.task.id, trial_name=self.trial.name, trial_uri=self.trial.as_uri(),
                      task_id={"path": task_path}, task_checksum="fixture", config={"task": {"path": task_path}},
                      finished_at="2025-10-01T00:00:00Z", agent_info={"name": "fixed", "version": "1"})
        store_json(self.trial / "result.json", native)
        store_json(self.trial.parent / "result.json", {"stats": {"n_total_trials": 1}})

        def grades(expected):
            qb = load_json(self.trial / "verifier/reward.json").get("score")
            harbor = load_json(self.trial / "result.json")
            rewards = (harbor["verifier_result"] or {}).get("rewards", {})
            self.assertEqual((qb, rewards.get("score")), (expected, expected))
            self.assertEqual(harbor["reward_valid"], expected is not None)
            group, = load_json(self.trial.parent / "result.json")["stats"]["evals"].values()
            self.assertEqual(group["n_trials"], int(expected is not None))
            self.assertEqual(load_json(self.root / "summary.json")["scores"][0]["mean"], expected)

        with patch("quant_bench.grading.LocalSnapshotStore", side_effect=OSError("offline")):
            self.assertEqual(grade_trial(self.trial)["status"], "infrastructure_failure")
        grades(None)
        with patch("quant_bench.grading.LocalSnapshotStore") as store, patch("quant_bench.grading.score",
                return_value={self.task.primary_metric: .12}):
            store.return_value.__enter__.return_value = Mock(snapshot_sha256="fixed", snapshot_id="test", max_cutoff_date=None)
            self.assertEqual(grade_trial(self.trial)["status"], "scored")
        grades(.12)
        with patch("quant_bench.grading.LocalSnapshotStore", side_effect=OSError("offline")), \
             patch.object(sys, "argv", ["quant-bench", "grade", "--trial", str(self.trial)]), \
             redirect_stdout(StringIO()), self.assertRaises(SystemExit) as exit_code:
            main()
        self.assertEqual(exit_code.exception.code, 1)
        self.assertEqual(load_json(self.trial / "verifier/result.json")["status"], "scored")
        failed = load_json(self.trial / "verifier/last_failed_retry.json")
        self.assertTrue(failed["previous_score_retained"])
        self.assertIn("offline", failed["error"])
        grades(.12)

    def test_quarterly_archive_is_published_only_when_complete(self):
        task = Task.load(resource_root() / "Legacy/tasks/strategy_improvement/rebalance_medium_001/task.yaml")
        submission = self.trial / "submission"
        submission.mkdir()
        (submission / "strategy.py").write_text(task.baseline)
        (self.trial / "quantbench").mkdir()
        store_json(self.trial / "quantbench/execution.json", {"submission_sha256": bundle_digest(submission)})
        snapshot = {"path": "/market", "sha256": "fixed", "cutoff_date": None}
        complete = True

        def replay(task, session, answer, image, scratch):
            for i in range(1, 4):
                path = scratch / f"window-{i}"
                path.mkdir()
                (path / "nav.parquet").write_bytes(b"nav" if complete else b"partial")
                if complete or i < 3:
                    (path / "trades.parquet").write_bytes(b"trades")
            return {task.primary_metric: 0.25}

        with (patch("quant_bench.harbor.matrix.inputs", return_value=(task, snapshot, {"budget": {}})),
              patch("quant_bench.grading.LocalSnapshotStore") as store,
              patch("quant_bench.grading.score", side_effect=replay)):
            store.return_value.__enter__.return_value = Mock(snapshot_sha256="fixed", snapshot_id="test", max_cutoff_date=None)
            first = grade_trial(self.trial, refresh_summary=False)
            verifier = self.trial / "verifier"
            archive = verifier / first["window_artifacts"]
            self.assertEqual(sorted(p.relative_to(archive).as_posix() for p in archive.rglob("*.parquet")),
                             [f"window-{i}/{f}.parquet" for i in (1, 2, 3) for f in ("nav", "trades")])
            digest = bundle_digest(archive)
            self.assertEqual(grade_trial(self.trial, refresh_summary=False), first)
            complete = False
            failed = grade_trial(self.trial, refresh_summary=False)
            self.assertTrue(failed["previous_score_retained"])
            self.assertIn("window-3/trades.parquet", failed["error"])
            self.assertEqual(load_json(verifier / "result.json"), first)
            self.assertEqual(bundle_digest(archive), digest)
            self.assertEqual(list(archive.parent.iterdir()), [archive])

    def test_missing_frozen_directory_preserves_score_until_recovered(self):
        self.assertEqual(grade_trial(self.trial)["status"], "no_submission")
        answer = self.submit()
        with patch("quant_bench.grading.LocalSnapshotStore") as store, patch("quant_bench.grading.score", return_value={"rank_ic": .12}):
            store.return_value.__enter__.return_value = Mock(snapshot_sha256="fixed", snapshot_id="sample", max_cutoff_date=None)
            self.assertEqual(grade_trial(self.trial)["status"], "scored")
            moved = answer.rename(self.root / "temporary-outage")
            retry = grade_trial(self.trial)
            self.assertEqual(retry["failure_stage"], "submission_storage")
            self.assertTrue(retry["previous_score_retained"])
            self.assertEqual(load_json(self.trial / "verifier/reward.json")["score"], .12)
            moved.rename(answer)
            self.assertEqual(grade_trial(self.trial)["status"], "scored")

    def test_retry_rejects_cutoff_only_change(self):
        import yaml
        from test_snapshot_store import SyntheticBaoStockClient
        from quant_bench.data.snapshot import LocalSnapshotStore
        from quant_bench.collect.snapshot import build_snapshot
        from quant_bench.harbor.matrix import prepare

        market = self.root / "market"
        build_snapshot(output_dir=market, universe_spec="sh600000,sh600036,sz000001",
                       start_date=date(2023, 12, 1), end_date=date(2024, 12, 31),
                       bs_client=SyntheticBaoStockClient(), workers=1, derive_price_limits=True, with_corpus=False)
        path = market / "manifest.json"
        manifest = load_json(path)
        manifest["cutoff_date"] = "2024-12-31"
        store_json(path, manifest)
        config = self.root / "run.yaml"
        config.write_text(yaml.safe_dump(dict(snapshots={"cn": str(market)},
                          harnesses={"fixed": {"type": "external", "command": ["python", "client.py"]}},
                          matrix=[dict(tasks=["factor_large_cap_daily"], methods=["fixed"], windows=[1])])))
        experiment = self.root / "cutoff-test"
        job, = prepare(config, experiment)
        self.trial = experiment / "group-001/attempt"
        self.trial.mkdir(parents=True)
        store_json(self.trial / "config.json", {"task": job["tasks"][0]})
        self.submit()
        snapshot, = load_json(experiment / "experiment.json")["snapshots"].values()
        self.assertEqual(snapshot["cutoff_date"], "2024-12-31")
        manifest["cutoff_date"] = "2024-12-30"
        store_json(path, manifest)
        with LocalSnapshotStore(market) as store:
            self.assertEqual(store.snapshot_sha256, snapshot["sha256"])
        with patch("quant_bench.grading.score") as scorer:
            result = grade_trial(self.trial)
            scorer.assert_not_called()
        self.assertEqual(result["status"], "infrastructure_failure")
        self.assertIn("expected 2024-12-31, got 2024-12-30", result["error"])
        self.assertNotIn("score", load_json(self.trial / "verifier/reward.json"))

    def test_no_submission(self):
        self.assertEqual(grade_trial(self.trial)["status"], "no_submission")

    def test_reject_changed_task(self):
        self.submit()
        (self.root / "tasks" / self.task.id / "task.yaml").write_text("changed")
        result = grade_trial(self.trial)
        self.assertEqual(result["status"], "infrastructure_failure")
        self.assertIn("task package has changed", result["error"])

    def test_reject_changed_data_or_answer(self):
        answer = self.submit()
        with patch("quant_bench.grading.LocalSnapshotStore") as store:
            market = store.return_value.__enter__.return_value
            market.snapshot_sha256 = "other"
            self.assertIn("snapshot changed", grade_trial(self.trial)["error"])
            market.snapshot_sha256, market.snapshot_id, market.max_cutoff_date = "fixed", "sample", None
            (answer / "factor.json").write_text("{}")
            self.assertIn("answer changed", grade_trial(self.trial)["error"])

class FrozenFeatureTests(unittest.TestCase):
    def test_host_cache_reuses_only_identical_feature_inputs(self):
        import pandas as pd
        from types import SimpleNamespace
        from quant_bench.grading import FrozenPredictionSession
        from quant_bench.data.session import Session
        import os

        table = pd.DataFrame({"close":[10.,11.],"in_universe":[True,False]},
                             index=pd.MultiIndex.from_tuples([("X",pd.Timestamp("2024-01-02")),
                                                              ("Y",pd.Timestamp("2024-01-02"))], names=["symbol","date"]))
        def fixture():
            obj = FrozenPredictionSession.__new__(FrozenPredictionSession)
            obj.task = SimpleNamespace(prediction_level="hard", prediction_inputs="mixed",
                                       feature_library=SimpleNamespace(digest="library-1"))
            obj.snapshot_store = SimpleNamespace(snapshot_sha256="market")
            obj.history = lambda stage: table
            obj.feature_panels = {}
            return obj
        def compute(session, stage):
            session.feature_panels[stage] = table[["close"]].copy()
            return session.feature_panels[stage]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, QUANT_BENCH_PREDICTION_CACHE=tmp), \
             patch.object(Session,"prediction_features",autospec=True,side_effect=compute) as calc:
            a = fixture().prediction_features("test")
            b = fixture().prediction_features("test")
            pd.testing.assert_frame_equal(a,b)
            self.assertEqual(calc.call_count,1)
            table.iloc[1,1] = True
            fixture().prediction_features("test")
            self.assertEqual(calc.call_count,2)
