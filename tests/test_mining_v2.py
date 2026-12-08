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
from quant_bench.evaluation.mining import MiningStage, apply_eligibility, rules_digest
from quant_bench.grading import load_grading_task
from quant_bench.research.protocol import instructions
from quant_bench.runner import Run
from test_mining import ROOT, task
from test_v3 import fixture, sample, set_prices


class EligibilityTests(unittest.TestCase):
    def test_rules_and_public_budget(self):
        files = list((ROOT / "tasks/factor").glob("??_?d_*.yaml"))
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
            if t.reference_library:
                self.assertEqual(t.evaluator_version, "rank-mining-v2")
                self.assertEqual(public["mining_rules"]["min_residual_variance_ratio"], .05)
                self.assertIn("residual_variance_ratio >= 0.05", prompt)
                self.assertNotIn("clone earns zero", prompt)
            else:
                self.assertNotIn("min_residual_variance_ratio", public["mining_rules"])
                self.assertEqual(t.evaluator_version, "rank-mining-v1")
        for kind in ("prediction", "portfolio", "end_to_end"):
            self.assertEqual(sample(kind).python_call_timeout_seconds, 300)

    def test_validate_and_digest(self):
        t = task()
        cfg = t.model_dump()
        for invalid in (None, 0, -1, True, 1.1, "0.05"):
            with self.assertRaises(ValueError):
                Task.model_validate(dict(cfg, mining_rules=dict(cfg["mining_rules"],
                                                              min_residual_variance_ratio=invalid)))
        for invalid in (0, -1, True, 1.1, "300"):
            with self.assertRaises(ValueError):
                Task.model_validate(dict(cfg, python_call_timeout_seconds=invalid))
        missing = cfg["mining_rules"].copy()
        missing.pop("min_residual_variance_ratio")
        with self.assertRaises(ValueError):
            Task.model_validate(dict(cfg, mining_rules=missing))
        d = rules_digest(t)
        t.mining_rules.min_residual_variance_ratio = .1
        self.assertNotEqual(d, rules_digest(t))

    def test_inclusive_boundary_preserves_negative_scores(self):
        for name in ("cn_1d_medium", "us_5d_hard"):
            t = task(name)
            for ratio in [None, .0499999, .05, .35]:
                stats = dict(eligibility="eligible", residual_variance_ratio=ratio, reasons=[])
                stats[t.primary_metric] = -.004
                result = apply_eligibility(t, stats)
                if ratio is not None and ratio >= .05:
                    self.assertEqual(result[t.primary_metric], -.004)
                    self.assertEqual(result["eligibility"], "eligible")
                else:
                    self.assertIsNone(result[t.primary_metric])
                    self.assertEqual(result["eligibility"], "ineligible")

    def test_joint_span_passes_pairwise_check_but_fails_gate(self):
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
                self.assertIn("redundant", r["reasons"][0])
                self.assertIsNone(r["incremental_ic"])
            self.assertGreater(stage.score(stage.labels)["incremental_ic"], .9)

    def test_historical_contract_restores_only_old_policy(self):
        for name in ("cn_5d_hard", "us_1d_medium", "us_1d_easy"):
            t = task(name)
            contract = t.model_dump(mode="json")
            contract.pop("python_call_timeout_seconds")
            contract["mining_rules"].pop("min_residual_variance_ratio", None)
            contract["mining_rules"]["rule"] = "rank-mining-v1"
            with tempfile.TemporaryDirectory() as d:
                (Path(d)/"task.json").write_text(json.dumps(contract))
                old = load_grading_task(ROOT/"tasks/factor"/(name+".yaml"), Path(d))
                self.assertEqual(old.evaluator_version, "rank-mining-v1")
                self.assertIsNone(old.python_call_timeout_seconds)
                self.assertEqual(old.model_dump(mode="json", exclude={"python_call_timeout_seconds"}), contract)
                stats = dict(residual_variance_ratio=0., eligibility="eligible", reasons=[], incremental_ic=0.)
                self.assertEqual(apply_eligibility(old, stats)["incremental_ic"], 0.)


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
