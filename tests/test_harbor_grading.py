"""A submission survives a failed verifier and a retry replaces that trial's reward."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from quant_bench.contracts import Task
from quant_bench.grading import evaluator_digest, grade_trial
from quant_bench.harbor import load_json, store_json
from quant_bench.harbor.matrix import freeze
from quant_bench.research.runtime import bundle_digest
from quant_bench.resources import resource_root
from quant_bench.walk_forward import expand


class HarborGradingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.task = expand(Task.load(resource_root() / "tasks/factor/factor_cn_1d_easy/task.yaml"))[0]
        frozen = self.root / "tasks" / self.task.id
        freeze(self.task, frozen)
        group = {"tasks": [self.task.id], "methods": ["fixed"], "repeats": 1, "budget": {}}
        record = {"snapshots": {"s": {"path": "/market", "sha256": "fixed"}},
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
            store.return_value.__enter__.return_value = Mock(snapshot_sha256="fixed", snapshot_id="sample")
            score.return_value = {self.task.primary_metric: 0.12}
            for _ in range(2):
                self.assertEqual(grade_trial(self.trial)["status"], "scored")
            self.assertEqual(score.call_count, 2)
        self.assertEqual(bundle_digest(answer), digest)
        self.assertEqual(load_json(self.trial / "verifier/reward.json")["score"], 0.12)
        rows = load_json(self.root / "summary.json")["scores"]
        self.assertEqual([(r["valid"], r["total"]) for r in rows], [(1, 1)])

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
            market.snapshot_sha256, market.snapshot_id = "fixed", "sample"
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
