"""Rule-level checks plus opt-in integration through the production container API."""
from contextlib import nullcontext
from datetime import date
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import pandas as pd

from quant_bench.contracts import Task, CandidateError, DataUnavailable
from quant_bench.evaluation import audit, fraction
from quant_bench.evaluation.audit_reference import RULES, public_case, reference_sources
from quant_bench.evaluation.diagnosis import rules_digest
from quant_bench.evaluation.pipeline import required_files, score_submission
from quant_bench.harbor import ROOT, task_source
from quant_bench.grading import grade_run
from quant_bench.harbor.summary import audit_summary, summarize
from quant_bench.runner import Run
from quant_bench.research.protocol import instructions


def examples():
    matrix = json.loads((ROOT/"harbor/harbor-diagnosis.json").read_text())
    return [Task.load(task_source(Path(x["path"]).name)) for x in matrix["tasks"]]


def one(truth="logic", market="cn"):
    return next(t for t in examples() if t.market == market and t.diagnosis == "audit"
                and t.diagnosis_rules.truth == truth)


def reference(task):
    features, strategy = RULES[task.diagnosis_rules.rule]

    def invoke(**args):
        if "closes" in args:
            return features(args["closes"])
        return strategy(**args)
    return invoke


class Panel:
    def partition(self, stage):
        symbols = list(public_case()["closes"])
        index = pd.MultiIndex.from_product([symbols, pd.bdate_range("2025-07-01", periods=16)],
                                           names=["symbol", "date"])
        closes = [x for xs in public_case()["closes"].values() for x in xs * 2]
        return pd.DataFrame({"close": closes, "in_universe": True}, index=index)


class DiagnosisContracts(unittest.TestCase):
    def test_public_packages_equivalent_and_opaque(self):
        tasks = examples()
        self.assertEqual(len(tasks), 7)
        for market, universe in (("cn", "csi300+csi500"), ("us", "sp500")):
            group = [t for t in tasks if t.market == market and t.diagnosis == "audit"]
            self.assertEqual({t.diagnosis_rules.truth for t in group}, {"clean", "logic", "leakage"})
            texts = set()
            for task in group:
                folder = ROOT/"harbor/tasks"/task.id
                prompt = (folder/"instruction.md").read_text()
                self.assertEqual(prompt, instructions(task))
                self.assertEqual(task.universe, universe)
                texts.add(prompt.replace(task.id, "id"))
                self.assertEqual(required_files(task), ("diagnosis.json",))
                for token in ("diagnosis_rules", str(task.test[0]), task.baseline, task.baseline_features,
                              task.public_log, task.diagnosis_rules.rule, '"truth"'):
                    self.assertNotIn(token, prompt)
                mutated = task.model_copy(update={"diagnosis_rules": task.diagnosis_rules.model_copy(
                    update={"seed": 173, "truth": "clean"})})
                self.assertEqual(instructions(mutated), prompt)
                self.assertNotEqual(rules_digest(mutated), rules_digest(task))
            self.assertEqual(len(texts), 1)

    def test_audit_inputs_include_unheld_symbols_and_only_outputs_can_omit_them(self):
        task = one()
        prompt = instructions(task)
        self.assertIn("set(scores) == set(weights)", prompt)
        self.assertIn("set(closes) == set(weights)", prompt)
        self.assertIn("Only the output may omit symbols", prompt)
        example = {"AAA": 0, "BBB": 0.2, "CCC": 0}
        self.assertIn(json.dumps(example), prompt)
        closes = {s: public_case()["closes"][s] for s in example}
        case = audit.validate_case(dict(closes=closes, weights=example, cutoff=4))
        for weights in ({"BBB": 0.2}, dict(example, DDD=0)):
            with self.assertRaises(CandidateError):
                audit.validate_case(dict(case, weights=weights))
        feature = RULES[task.diagnosis_rules.rule][0]
        self.assertEqual(audit.scores_at(case, feature), {s: xs[3] for s, xs in feature(closes).items()})
        self.assertTrue(audit.legal_weights({"AAA": 0.1}, example, task.portfolio))
        # Omitting the held BBB sells 20%, so buying 30% would exceed the 40% limit.
        self.assertFalse(audit.legal_weights({"AAA": 0.3}, example, task.portfolio))
        for probe in audit.hidden_cases(task, Panel()):
            self.assertEqual(audit.scores_at(probe, feature).keys(), probe["weights"].keys())

    def test_rules_required_and_task_independent(self):
        for t in examples() + [Task.load(ROOT/"examples/diagnosis/cn_daily_001.yaml")]:
            cfg = t.model_dump(mode="json")
            del cfg["diagnosis_rules"]
            with self.assertRaises(ValueError):
                Task.model_validate(cfg)
        t = one()
        changed = Task.model_validate(dict(t.model_dump(), id="other-id", universe="csi500",
                                           test=[date(2026, 1, 1), date(2026, 2, 1)]))
        self.assertEqual(audit.behavior(changed, reference(changed), audit.hidden_cases(changed, Panel())), (1, 1))
        self.assertNotIn("2026-01-01", instructions(changed))

    def test_rule_digest_required_on_replay(self):
        task = one().model_copy(update={"universe": ["sh600001", "sh600002", "sh600003"]})
        with tempfile.TemporaryDirectory() as tmp:
            frozen = Path(tmp)/"frozen"
            frozen.mkdir()
            (frozen/"task.json").write_text(task.model_dump_json())
            (frozen/"result.json").write_text(json.dumps({"rules_sha256": "0"*64}))
            with self.assertRaisesRegex(ValueError, "diagnosis rules"):
                grade_run(task, frozen, Path(tmp)/"new", None)

    def test_partial_credit_and_controls(self):
        for truth in ("logic", "leakage"):
            for verdict, witness, fix, normal, expected in [
                    (truth, True, 1, 1, 100), (truth, False, 1, 1, 75),
                    ("logic" if truth == "leakage" else "leakage", True, 1, 1, 75),
                    (truth, True, 0, 0, 50), (truth, False, 0, 0, 25), (truth, True, .5, .25, 68.75)]:
                self.assertEqual(audit.results(truth, verdict, witness, fix, normal)["audit_score"], expected)
        self.assertEqual(audit.results("clean", "clean")["audit_score"], 100)
        self.assertEqual(audit.results("clean", "logic", True, 1, 1)["audit_score"], 0)
        rows = [{"status": "scored", "metrics": audit.results(t, v)} for t, v in
                [("clean", "clean"), ("clean", "logic"), ("logic", "logic"), ("leakage", "clean")]]
        self.assertEqual(audit_summary(rows)["macro_score"], 25)
        self.assertEqual(audit_summary(rows)["false_positive_rate"], .5)
        self.assertIsNone(audit_summary(rows[:2])["macro_score"])

    def test_witness_validation(self):
        audit.validate_case(public_case())
        for patch_data in ({"cutoff": 8}, {"cutoff": True}, {"code": "print(42)"}, {"weights": {}},
                           {"weights": dict.fromkeys(public_case()["weights"], .6)}):
            with self.assertRaises(CandidateError):
                audit.validate_case(dict(public_case(), **patch_data))
        for value in (None, True, 0, -1, float("nan"), float("inf"), "1", 1e99):
            case = public_case()
            case["closes"]["AAA"][3] = value
            with self.assertRaises(CandidateError):
                audit.validate_case(case)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"witness.json"
            for payload in ('{"a":1,"a":2}', '[]', ' ' * 65537):
                file.write_text(payload)
                with self.assertRaises(CandidateError):
                    audit.document(file)

    def test_prevent_shortcuts(self):
        for t in (one("logic"), one("leakage", "us")):
            cases = audit.hidden_cases(t, Panel())
            self.assertEqual(audit.behavior(t, reference(t), cases), (1, 1))
            for shortcut in ("zero", "cash", "equal"):
                def cheating(**kw):
                    if "closes" in kw and shortcut == "zero":
                        return {s: [None]*3 + [0.] * (len(p)-3) for s, p in kw["closes"].items()}
                    if "scores" in kw and shortcut != "zero":
                        return dict.fromkeys(kw["weights"], 0. if shortcut == "cash" else 1/len(kw["weights"]))
                    return reference(t)(**kw)
                self.assertNotEqual(audit.behavior(t, cheating, cases), (1, 1))

    def test_public_trial_cannot_probe_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for verdict in ("logic", "clean"):
                (root/"diagnosis.json").write_text(json.dumps({"verdict": verdict}))
                with patch.object(audit, "worker", return_value=nullcontext(reference(one()))):
                    feedback = [audit.score_audit(one(truth), None, root, None, "validation", None)
                                for truth in ("logic", "leakage", "clean")]
                self.assertEqual(feedback[0], feedback[1])
                self.assertEqual(feedback[1], feedback[2])
                self.assertFalse(set(feedback[0]) - {"public_weights", "legal", "format_ok"})


class FractionChecks(unittest.TestCase):
    def test_interpolation_and_scalar_boundary(self):
        w = {"a": .4, "b": 0.}
        goal = {"a": 0., "b": .4}
        for alpha in (0., .5, 1.):
            ret = fraction.interpolate(w, goal, {"max_turnover": .4}, alpha)
            self.assertAlmostEqual(ret["a"], .4-.2*alpha)
            self.assertAlmostEqual(ret["b"], .2*alpha)
            self.assertEqual(fraction.interpolate(w, w, {"max_turnover": .4}, alpha), w)
        for value in (True, None, [], {}, -1, 1.01, float("nan"), float("inf")):
            with self.assertRaises(CandidateError):
                fraction.interpolate(w, goal, {"max_turnover": .4}, value)

    def test_required_window_without_sharpe_is_unscored(self):
        t = examples()[-1]
        invalid = fraction.paired_metrics([{"delta_sr": v} for v in (0.1, None, 0.2)])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"trial"
            (folder/"verifier").mkdir(parents=True)
            (folder/"config.json").write_text("{}")
            run = SimpleNamespace(task=t, session=None, library_batch=False,
                                  report=SimpleNamespace(path=folder, notify=lambda *a: None),
                                  final={"bundle": "bundle", "image": "fixture"})
            result = {}
            with patch("quant_bench.runner.score_submission", return_value=invalid):
                Run.grade_final(run, result)
            self.assertEqual(result["status"], "no_valid_score")
            self.assertEqual(result["metrics"]["valid_windows"], 2)
            self.assertIsNone(result["metrics"]["median_delta_sr"])
            (folder/"verifier/result.json").write_text(json.dumps(result))
            report = summarize(Path(tmp))
            self.assertEqual(report["scored"], 0)
            self.assertEqual(report["statuses"], {"no_valid_score": 1})

    def test_disjoint_windows_and_missing_results(self):
        t = examples()[-1]
        self.assertEqual(t.primary_metric, "median_delta_sr")
        cfg = t.model_dump(mode="json")
        cfg["diagnosis_rules"]["windows"][1][0] = "2025-09-30"
        with self.assertRaises(ValueError):
            Task.model_validate(cfg)
        values = [.05, -.1, .2]
        pairs = [{"delta_sr": x} for x in values]
        out = fraction.paired_metrics(pairs)
        self.assertEqual(out["median_delta_sr"], median(values))
        self.assertAlmostEqual(out["win_rate"], 2/3)
        pairs[1]["delta_sr"] = None
        self.assertIsNone(fraction.paired_metrics(pairs)["median_delta_sr"])
        with patch.object(fraction, "replay", return_value={"sr": None}):
            with self.assertRaises(DataUnavailable):
                fraction.baseline(t, None, None, None)


@unittest.skipUnless(os.getenv("QUANT_BENCH_DOCKER_TESTS") == "1", "requires Docker")
class IsolatedAudit(unittest.TestCase):
    def test_fraction_windows_are_independent_and_scalar_only(self):
        t = examples()[-1]
        dates = [d for start, _ in (t.validation, *t.diagnosis_rules.windows)
                 for d in pd.bdate_range(start, periods=8)]
        idx = pd.MultiIndex.from_product([t.universe, dates], names=["symbol", "date"])
        frame = pd.DataFrame(10., index=idx, columns=["open", "close", "low", "high", "volume"])
        frame["open"] = [10., 10., 11., 10., 9., 13., 12., 11.] * (len(idx)//8)
        session = SimpleNamespace(history=lambda stage: frame, confirmed_open_halt=None)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            folder.chmod(0o755)
            code = folder/"strategy.py"
            def grade(body, stage="test"):
                code.write_text("def rebalance_fraction(as_of_date, history, portfolio, target_weights, constraints):\n"
                                "    assert history.date.max() == as_of_date\n"
                                "    assert len(target_weights) == len(portfolio['weights'])\n    " + body + "\n")
                code.chmod(0o444)
                return score_submission(t, session, folder, "quant-bench-research:2", stage)
            self.assertEqual(grade("return 1", "validation")["delta_sr"], 0)
            same = grade("return 1")
            self.assertEqual(same["valid_windows"], 3)
            self.assertEqual(same["median_delta_sr"], 0.)
            self.assertTrue(all(p["candidate"] == p["baseline"] for p in same["windows"]))
            no_sr = grade("return 0 if as_of_date.startswith('2025-10') else 1")
            self.assertEqual(no_sr["valid_windows"], 2)
            self.assertIsNone(no_sr["median_delta_sr"])
            with self.assertRaises(CandidateError):
                grade("return target_weights", "validation")


    def test_partial_submissions_in_real_sandbox(self):
        t = one()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            def save(name, value):
                (root/name).write_text(value)
                (root/name).chmod(0o444)
            def grade():
                return score_submission(t, Panel(), root, "quant-bench-research:2", "test")["audit_score"]
            save("diagnosis.json", '{"verdict":"logic"}')
            self.assertEqual(grade(), 25)
            for name, body in reference_sources(t.diagnosis_rules.rule).items():
                save(name, body)
            self.assertEqual(grade(), 75)
            save("witness.json", json.dumps(public_case()))
            save("diagnosis.json", '{"verdict":"leakage"}')
            self.assertEqual(grade(), 75)
            save("diagnosis.json", '{"verdict":"logic"}')
            save("strategy.py", 'raise RuntimeError("broken strategy")')
            self.assertEqual(grade(), 50)
            t = one("clean")
            self.assertEqual(grade(), 0)
            save("diagnosis.json", '{"verdict":"clean"}')
            self.assertEqual(grade(), 100)

    def test_original_faults_and_real_controls(self):
        for t in examples()[:-1]:
            with self.subTest(t=t.id), audit.original(t, "quant-bench-research:2", time.monotonic()+60) as f:
                stable, _ = audit.compare_time(f, public_case(), RULES[t.diagnosis_rules.rule][0])
                self.assertEqual(not stable, t.diagnosis_rules.truth == "leakage")
                if t.diagnosis_rules.truth == "clean":
                    self.assertEqual(audit.behavior(t, f, audit.hidden_cases(t, Panel())), (1, 1))
                else:
                    self.assertTrue(audit.reproduces(t, f, public_case()))
