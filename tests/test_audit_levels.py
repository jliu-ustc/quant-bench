"""Versioned private audit rules and their public experiment contract."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

from audit_acceptance import tasks, witness
from test_diagnosis import Panel
from quant_bench.contracts import CandidateError, Task
from quant_bench.evaluation.diagnosis import audit, scenarios as audit_scenarios
from quant_bench.evaluation.diagnosis.levels import HARD as audit_hard, MEDIUM as audit_medium
from quant_bench.evaluation.diagnosis.audit import rates
from quant_bench.evaluation.diagnosis.audit import rules_digest
from quant_bench.harbor import ROOT
from quant_bench.harbor.summary import audit_levels, summarize
from quant_bench.research.protocol import instructions


class AuditLevels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = tasks()

    def select(self, level, market, truth="logic"):
        return next(t for t in self.bank if (t.diagnosis_rules.difficulty, t.market,
                    t.diagnosis_rules.truth) == (level, market, truth))

    def test_balanced_matrix_and_opaque_packages(self):
        self.assertEqual(len({t.id for t in self.bank}), 18)
        self.assertEqual(len({(t.max_trials, t.max_python_calls, t.timeout_seconds)
                              for t in self.bank}), 1)
        for level in ("easy", "medium", "hard"):
            for market in ("cn", "us"):
                group = [t for t in self.bank if t.market == market and t.diagnosis_rules.difficulty == level]
                self.assertEqual(Counter(t.diagnosis_rules.truth for t in group),
                                 {"logic": 1, "leakage": 1, "clean": 1})
                self.assertEqual(len({instructions(t).replace(t.id, "id") for t in group}), 1)
                self.assertEqual(len({rules_digest(t) for t in group}), 3)
                for t in group:
                    from quant_bench.harbor.matrix import public_package
                    package = Path(self.enterContext(tempfile.TemporaryDirectory())) / t.id
                    public_package(t, package)
                    prompt = (package / "instruction.md").read_text()
                    self.assertEqual(prompt, instructions(t))
                    self.assertEqual(t.evaluator_version, "diagnosis-audit-1" if level == "easy"
                                     else "diagnosis-audit-2")
                    self.assertEqual(t.universe, "sp500" if market == "us" else "csi300+csi500")
                    self.assertNotIn("difficulty", t.diagnosis_rules.model_dump())
                    for item in ("diagnosis_rules", t.diagnosis_rules.rule,
                                 t.public_log, t.baseline, str(t.test[0])):
                        self.assertNotIn(item, prompt)
                    self.assertTrue(t.public_log.strip())
                    spec = t.diagnosis_rules.model_copy(update={"seed": 0})
                    other = t.model_copy(update={"diagnosis_rules": spec})
                    self.assertEqual(instructions(other), prompt)
                    self.assertNotEqual(rules_digest(other), rules_digest(t))

    def test_market_and_rule_validation(self):
        spec = self.select("medium", "cn").model_dump(mode="json")
        for rule in ("unknown", "vol-floor-v1", "ridge-risk-v1"):
            spec["diagnosis_rules"]["rule"] = rule
            with self.assertRaises(ValueError):
                Task.model_validate(spec)

    def test_malformed_or_fabricated_state(self):
        for market in ("cn", "us"):
            t = self.select("hard", market)
            sample = witness(t)
            audit_scenarios.validate_case(t, sample)
            errors = [{"cutoff": True}, {"cutoff": -1}, {"expected": {}}, {"fills": {}}]
            if market == "cn":
                errors += [{"blocks": sample["blocks"] * 2}, {"events": sample["events"] * 2},
                           {"events": sample["events"][1:]}, {"days": 9}]
            else:
                errors += [{"risk": {}}, {"x": [0.]}, {"previous": ["A"] * 3},
                           {"weights": dict(sample["weights"], DDD=.1)},
                           {"opens": [float("nan")] * len(sample["x"])}]
            for update in errors:
                with self.subTest(market=market, update=update), self.assertRaises(CandidateError):
                    audit_scenarios.validate_case(t, dict(sample, **update))

    def test_information_sets_and_actual_fills(self):
        t = self.select("hard", "cn")
        case = witness(t)
        scores, state, target = audit_scenarios.decision(t, case)
        self.assertEqual(scores["AAA"], 3)
        self.assertGreater(state["previous"]["AAA"], 0.)
        self.assertEqual(state["weights"]["AAA"], 0.)
        self.assertEqual(target["AAA"], 0.)
        self.assertGreater(state["weights"]["BBB"], 0.)
        self.assertEqual(audit_scenarios.reference_signal(
            audit_scenarios.feature_inputs(case, 2)[0])["AAA"], 9)
        for market in ("cn", "us"):
            case = witness(self.select("hard", market))
            full, prefix, shock = audit_scenarios.feature_inputs(case, case["cutoff"])
            ref = audit_scenarios.reference_signal
            self.assertEqual(ref(full), ref(prefix))
            self.assertEqual(ref(full), ref(shock))
        self.assertAlmostEqual(ref(full)["forecast"], .02/4)
        known = deepcopy(full)
        known["opens"][known["as_of"]] = 98.
        self.assertLess(ref(known)["forecast"], 0.)

    def test_suites_reject_empty_or_constant_replacements(self):
        def empty(**kwargs):
            if "closes" in kwargs:
                data = kwargs["closes"]
                if "as_of" in data:
                    return dict.fromkeys(audit_scenarios.reference_signal(data), 0.)
                return {s: [0.] * len(prices) for s, prices in data.items()}
            return {}

        for market in ("cn", "us"):
            for level, suite in (("medium", audit_medium), ("hard", audit_hard)):
                t = self.select(level, market)
                groups = suite.behavior(t, empty, Panel())
                for truth in ("logic", "leakage"):
                    fix, kept = rates(groups, truth)
                    self.assertLess(fix, 1.)
                    self.assertLess(kept, 1.)
        with self.assertRaises(RuntimeError):
            rates({"logic": [], "leakage": [True], "normal": [True]}, "logic")

    def test_fractional_groups_and_coverage(self):
        groups = dict(logic=[True, False], leakage=[True, False, True], normal=[True])
        self.assertEqual(rates(groups, "logic"), (.5, .75))
        rows = [{"status": "scored", "difficulty": "hard", "metrics": audit.results(truth, verdict)}
                for truth, verdict in (("clean", "logic"), ("logic", "clean"), ("leakage", "leakage"))]
        rows.append({"status": "timeout", "difficulty": "hard"})
        stats = audit_levels(rows)["hard"]
        self.assertEqual((stats["scored"], stats["started"]), (3, 4))
        self.assertEqual(stats["false_positive_rate"], 1)
        self.assertEqual(stats["defect_score"], 12.5)
        self.assertEqual(stats["components"]["verdict_correct"], .5)
        self.assertIsNone(audit_levels(rows[:1])["hard"]["macro_score"])

    def test_summary_reads_frozen_rule_not_identifier(self):
        t = self.select("medium", "cn")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anonymous"
            run = path / "quantbench/runs/opaque"
            run.mkdir(parents=True)
            self.assertFalse((run/"task.json").exists())
            (path/"config.json").write_text("{}")
            (path/"verifier").mkdir()
            (path/"verifier/result.json").write_text(json.dumps(
                dict(status="scored", difficulty=t.diagnosis_rules.difficulty, metrics=audit.results("logic", "logic", True, 1, 1))))
            stats = summarize(Path(tmp))["audit_levels"]["medium"]
            self.assertEqual(stats["perfect"], 1)
            self.assertEqual(stats["defect_score"], 100)

    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires Docker")
    def test_witness_survives_public_and_hidden_grading(self):
        from audit_acceptance import fixture
        for level in ("medium", "hard"):
            task = self.select(level, "cn")
            folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
            folder.chmod(0o755)
            for name, body in fixture(task, self.bank).items():
                (folder / name).write_text(body)
            for stage in ("validation", "test"):
                result = audit.score_audit(task, Panel(), folder, "quant-bench-research:2",
                                           stage, time.monotonic()+600)
                if stage == "validation":
                    self.assertTrue(result["format_ok"])
                else:
                    self.assertEqual(result["reproduced"], 1)
                    self.assertEqual(result["audit_score"], 100)

    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires Docker")
    def test_unrepaired_programs_fail_their_targeted_probes(self):
        for t in self.bank:
            spec = t.diagnosis_rules
            if spec.difficulty == "easy" or spec.truth == "clean":
                continue
            suite = audit_medium if spec.difficulty == "medium" else audit_hard
            with self.subTest(task=t.id), audit.original(t, "quant-bench-research:2",
                                                       time.monotonic()+600) as invoke:
                self.assertTrue(suite.reproduces(t, invoke, suite.validate_case(t, witness(t))))
                fix, _ = rates(suite.behavior(t, invoke, Panel()), spec.truth)
                self.assertLess(fix, 1.)
