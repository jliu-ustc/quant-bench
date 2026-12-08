import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_benchmark import TestSkill, sample

from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.grading import grade_run
from quant_bench.runner import Run


class HarborGradingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = sample("portfolio")
        self.market = TestSkill()
        self.run = Run(self.task, self.market, self.root / "research")
        self.run.defer_grading = True
        self.addCleanup(self.run.close)
        self.source = "def weights(state):\n    return {}"

    def freeze(self):
        self.run.dispatch("submit_final", {"source": self.source}, "freeze")
        with patch.object(self.run, "score", side_effect=AssertionError("early score")):
            result = self.run.finish("completed")
        self.assertEqual(result["status"], "frozen")
        self.assertNotIn("metrics", result)
        with self.assertRaisesRegex(CandidateError, "closed"):
            self.run.dispatch("submit_final", {"source": self.source}, "second-freeze")

    def grade(self):
        return grade_run(
            self.task, self.run.report.path, self.root / "graded", self.market
        )

    def test_freeze_and_grade_and_tampering(self):
        self.freeze()
        result = self.grade()
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["metrics"]["arr"], 0.0)
        (self.run.report.path / "submissions/final.json").write_text(
            json.dumps({"source": "changed"})
        )
        with self.assertRaisesRegex(ValueError, "digest"):
            self.grade()

    def test_no_submission_and_timeout_remain_unscored(self):
        for status, expected in [
            ("completed", "no_submission"),
            ("timeout", "timeout"),
        ]:
            with self.subTest(status=status):
                run = Run(self.task, self.market, self.root / status)
                try:
                    run.defer_grading = True
                    run.finish(status)
                    result = grade_run(
                        self.task,
                        run.report.path,
                        self.root / (status + "-out"),
                        self.market,
                    )
                    self.assertEqual(result["status"], expected)
                    self.assertNotIn("metrics", result)
                finally:
                    run.close()

    def test_hidden_prediction_reads_the_frozen_bundle_in_place(self):
        from quant_bench.research.runtime import bundle_digest

        task = sample("prediction")
        run = Run(task, self.market, self.root / "prediction")
        self.addCleanup(run.close)
        run.defer_grading = True
        frozen = run.report.path
        model = frozen / "submissions/1.bundle"
        model.mkdir()
        (model / "predict.py").write_text("def predict(history, as_of, symbols): return {}")
        (model / "weights.bin").write_bytes(b"fitted weights")
        record = {"candidate": 1, "bundle": "submissions/1.bundle",
                  "sha256": bundle_digest(model), "image": "sha256:" + "1" * 64}
        run.trials.append(record)
        run.dispatch("submit_final", {"candidate": 1}, "final")
        run.finish("completed")
        output = self.root / "prediction-grade"
        with patch("quant_bench.runner.score_bundle", return_value={"rank_ic": 0.1}) as score:
            result = grade_run(task, frozen, output, self.market)
        self.assertEqual(result["scoring_status"], "scored")
        self.assertEqual(score.call_args.args[2:5], (model, record["image"], "test"))
        self.assertEqual((output / result["bundle"]).resolve(), model)
        self.assertEqual((output / result["final"]).resolve(), frozen / "submissions/final.json")

    def test_hidden_failures_keep_distinct_status(self):
        self.freeze()
        for error, status in [
            (CandidateError("bad weights"), "invalid_candidate"),
            (DataUnavailable("feed unavailable"), "data_unavailable"),
            (RuntimeError("engine failed"), "infrastructure_failure"),
        ]:
            with (
                self.subTest(status=status),
                patch.object(Run, "score", side_effect=error),
            ):
                self.assertEqual(self.grade()["status"], status)

    def test_exact_tool_limits(self):
        self.run.task = self.task.model_copy(update={"max_trials": 5})
        with patch.object(self.run, "score", return_value={"sr": 1.0}):
            for index in range(5):
                self.run.dispatch("trial", {"source": self.source}, str(index))
            with self.assertRaisesRegex(CandidateError, "budget exhausted"):
                self.run.dispatch("trial", {"source": self.source}, "six")
        prediction = Run(
            sample("prediction").model_copy(update={"max_python_calls": 15}),
            self.market,
            self.root / "model",
        )
        try:
            prediction.research.python_calls = 15
            with self.assertRaisesRegex(CandidateError, "budget exhausted"):
                prediction.dispatch("run_python", {"source": "print(1)"}, "sixteen")
        finally:
            prediction.close()


class FrozenLibraryTests(unittest.TestCase):
    def test_grader_reads_the_archived_library_after_original_is_moved(self):
        import shutil

        import yaml

        from quant_bench.grading import load_grading_task

        root = Path(__file__).resolve().parents[1]
        original = root / "examples/factor/cn_next_day_rank_001.yaml"
        task = yaml.safe_load(original.read_text())
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            shutil.copyfile(
                original.parent / task["factor_library_path"],
                folder / "reference-library.json",
            )
            task["factor_library_path"] = "moved-by-operator.json"
            (folder / "task.yaml").write_text(yaml.safe_dump(task))
            (folder / "task.json").write_text(json.dumps({"kind": "factor"}))
            pinned = load_grading_task(folder / "task.yaml", folder)
            self.assertEqual(
                pinned.factor_library_path, folder / "reference-library.json"
            )


class MarketSnapshotTests(unittest.TestCase):
    def test_parallel_reads_pin_one_response_and_detect_tampering(self):
        import gzip
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import Mock

        from quant_bench.contracts import DataConflict
        from quant_bench.data.market_snapshot import MarketSnapshot

        with tempfile.TemporaryDirectory() as directory:
            source = Mock()
            source.fetch.return_value = [{"close": 12.5}]
            market = MarketSnapshot(source, directory)
            with ThreadPoolExecutor(2) as pool:
                rows = list(
                    pool.map(
                        lambda _: market.fetch("bars", {"symbol": "test"}), range(2)
                    )
                )
            self.assertEqual(rows, [[{"close": 12.5}]] * 2)
            source.fetch.assert_called_once()
            (path,) = Path(directory).glob("*.json.gz")
            with gzip.open(path, "rt") as stream:
                saved = json.load(stream)
            saved["rows"] = [{"close": 0}]
            with gzip.open(path, "wt") as stream:
                json.dump(saved, stream)
            with self.assertRaises(DataConflict):
                market.fetch("bars", {"symbol": "test"})
