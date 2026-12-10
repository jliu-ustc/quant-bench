"""Eligibility, archival replay and research budgets for rank mining."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_bench.contracts import Task
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.factor.mining import MiningStage

from quant_bench.research.protocol import instructions
from quant_bench.runner import Run
from test_mining import ROOT, task
from test_v3 import fixture, sample, set_prices


class EligibilityTests(unittest.TestCase):
    def test_trial_and_hidden_grading_dispatch_to_factor_score(self):
        from types import SimpleNamespace
        from quant_bench.grading import score as grade
        t = task("cn_1d_easy")
        panel = pd.DataFrame({"close": [1., 2.]}, index=pd.MultiIndex.from_product(
            [pd.date_range("2024-01-02", periods=2), ["sh600000"]], names=["date", "symbol"]))
        class Stage:
            def __init__(self, name):
                self.name = name
                self.panel = panel

            def score(self, values):
                return {self.name: float(values.iloc[-1, 0])}

        session = SimpleNamespace(_mining_stages={k: Stage(k) for k in ("validation", "test")})
        run = SimpleNamespace(task=t, session=session)
        self.assertEqual(Run.score(run, "$close", "validation"), {"validation": 2.0})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "factor.json").write_text(json.dumps({"source": "$close"}))
            self.assertEqual(grade(t, session, path, None, path), {"test": 2.0})

    def test_rules_and_public_budget(self):
        files = list((ROOT / "Legacy/tasks/factor").glob("*/task.yaml"))
        self.assertEqual(len(files), 12)
        for path in files:
            t = Task.load(path)
            self.assertEqual((t.timeout_seconds, t.python_call_timeout_seconds), (8000, 300))
            public = t.public_config()
            self.assertEqual(public["python_call_timeout_seconds"], 300)
            self.assertNotIn("windows", public["mining_rules"])
            prompt = instructions(t)
            self.assertIn("300 seconds", prompt)
            self.assertIn("volume, vwap, y", prompt)
            self.assertIn("$vwap/$close", prompt)
            self.assertNotIn("min_residual_variance_ratio", public["mining_rules"])
            if t.reference_library:
                self.assertEqual(t.evaluator_version, "rank-mining-v3")
                self.assertIn("earns zero incremental IC", prompt)
            else:
                self.assertEqual(t.evaluator_version, "rank-mining-v1")
        for kind in ("prediction", "portfolio", "end_to_end"):
            self.assertEqual(sample(kind).python_call_timeout_seconds, 300)

    def test_validate_config(self):
        cfg = task().model_dump()
        with self.assertRaises(ValueError):
            Task.model_validate(dict(cfg, mining_rules=dict(cfg["mining_rules"], min_residual_variance_ratio=.05)))
        for invalid in (0, -1, True, 1.1, "300"):
            with self.assertRaises(ValueError):
                Task.model_validate(dict(cfg, python_call_timeout_seconds=invalid))

    def test_joint_reference_span_earns_zero(self):
        # With average ranks, floor(i / 150) and i % 150 jointly span i.
        stage = MiningStage.__new__(MiningStage)
        stage.task = task("us_1d_medium")
        stage.names = ["half", "position"]
        stage.masks = {}
        stage.labels = pd.DataFrame(np.random.default_rng(76).normal(size=(150, 300)))
        ordered = np.broadcast_to(np.arange(300), stage.labels.shape)
        stage.refs = np.stack([ordered//150, ordered%150], axis=2)
        for stage.stage, n in (("validation", 2), ("test", 3)):
            stage.cuts = np.array_split(np.arange(150), n)
            for scores in (ordered, -ordered, 2*ordered, ordered//150):
                r = stage.score(pd.DataFrame(scores))
                if scores is ordered:
                    self.assertLess(r["max_similarity"], .9)
                self.assertLess(r["residual_variance_ratio"], 1e-12)
                self.assertEqual(r["eligibility"], "eligible")
                self.assertEqual(r["incremental_ic"], 0.)
            self.assertGreater(stage.score(stage.labels)["incremental_ic"], .9)

    def test_near_clones_in_trial_and_hidden_scoring(self):
        from types import SimpleNamespace
        from quant_bench.grading import score as grade

        rng = np.random.default_rng(81)
        dates = pd.bdate_range("2025-01-02", periods=150, name="date")
        stocks = pd.Index([f"S{i:03d}" for i in range(300)], name="symbol")
        ref = pd.DataFrame(rng.normal(size=(len(dates), len(stocks))), index=dates, columns=stocks)
        candidate = ref + .08 * rng.normal(size=ref.shape)
        sparse = candidate.copy()
        sparse.iloc[:, :100] = np.nan
        panel = pd.DataFrame({"open": ref.stack(), "close": candidate.stack(), "high": sparse.stack()})

        reference_values = formula("$open", panel).reindex_like(ref).to_numpy()
        for name in ("us_1d_medium", "us_1d_hard"):
            t = task(name)
            stages = {}
            for period, count in (("validation", 2), ("test", 3)):
                stage = MiningStage.__new__(MiningStage)
                stage.task, stage.stage, stage.panel = t, period, panel
                stage.labels = candidate
                stage.names, stage.refs = ["reference"], reference_values[:, :, None]
                left = np.broadcast_to(np.arange(len(stocks)) < 150, ref.shape)
                stage.masks = {"left": left, "right": ~left} if t.difficulty == "hard" else {}
                stage.cuts = np.array_split(np.arange(len(dates)), count)
                stages[period] = stage
            session = SimpleNamespace(_mining_stages=stages)
            run = SimpleNamespace(task=t, session=session)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                for expr in ("$open", "$close", "-$close", "$high"):
                    (path / "factor.json").write_text(json.dumps({"source": expr}))
                    for result in (Run.score(run, expr, "validation"), grade(t, session, path, None, path)):
                        with self.subTest(task=name, expr=expr):
                            value = result[t.primary_metric]
                            if expr == "$high":
                                self.assertEqual(result["eligibility"], "ineligible")
                                self.assertIsNone(value)
                            else:
                                self.assertEqual(result["eligibility"], "eligible")
                                self.assertLess(result["residual_variance_ratio"], .05)
                                if expr == "$open":
                                    self.assertEqual(value, 0.)
                                elif expr == "$close":
                                    self.assertGreater(value, 0.)
                                else:
                                    self.assertLess(value, 0.)


class PythonCallTests(unittest.TestCase):
    def test_call_limit_and_watchdog(self):
        for limit, remaining, expected in [(300, 4800, 300), (300, 12.5, 12.5), (None, 1300, 1300)]:
            t = sample("factor").model_copy(update={"python_call_timeout_seconds": limit})
            with tempfile.TemporaryDirectory() as d:
                run = Run(t, None, d)
                self.addCleanup(run.close)
                with patch.object(run.research, "start"), patch.object(run.research, "remaining", return_value=remaining), \
                     patch("quant_bench.research.runtime.capture", side_effect=TimeoutError) as capture:
                    receipt = run.dispatch("run_python", {"source":"pass"}, "timeout")
                    self.assertTrue(receipt["timed_out"])
                    self.assertEqual(receipt["remaining_python_calls"], t.max_python_calls-1)
                    self.assertGreater(receipt["remaining_seconds"], 0)
                    cmd, _, watchdog, _ = capture.call_args.args
                    self.assertEqual(float(cmd[-3]), expected)
                    self.assertEqual(watchdog, expected+2)

    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires v2 research image")
    def test_timeout_kills_one_script_and_allows_new_call_and_freeze(self):
        t = sample("factor").model_copy(update={"python_call_timeout_seconds": 1})
        with tempfile.TemporaryDirectory() as d:
            run = Run(t, None, d)
            try:
                set_prices(run.session, fixture(t))
                args = {"source":"import time; open('saved','w').write('ok'); time.sleep(15)"}
                receipt = run.dispatch("run_python", args, "slow")
                self.assertTrue(receipt["timed_out"])
                self.assertEqual(receipt["exit_code"], 124)
                self.assertEqual(receipt["remaining_python_calls"], t.max_python_calls-1)
                self.assertGreater(receipt["remaining_seconds"], 0)
                self.assertEqual(receipt, run.dispatch("run_python", args, "slow"))
                ok = run.dispatch("run_python", {"source":"print(open('saved').read())"}, "next")
                self.assertEqual((ok["exit_code"], ok["output"].strip()), (0, "ok"))
                self.assertEqual(ok["remaining_python_calls"], t.max_python_calls-2)
                self.assertEqual(run.dispatch("submit_final", {"source":"$close"}, "end")["status"], "frozen")
            finally:
                run.close()
