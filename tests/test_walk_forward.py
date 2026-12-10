import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from quant_bench.contracts import Task
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation.factor.mining import validate_expression
from quant_bench.harbor.matrix import freeze
from quant_bench.harbor import ROOT
from quant_bench.research.protocol import instructions
from quant_bench.walk_forward import expand, aggregate
from quant_bench.baselines.factor import METHODS, alpha158, genetic_programming, grid, ridge, select, shortlist, train_ic


class WalkForwardTests(unittest.TestCase):
    def test_calendar_and_scope(self):
        for kind in ("factor", "prediction", "portfolio", "end_to_end", "diagnosis"):
            task = Task.load(next(p for p in sorted((ROOT / "Legacy/tasks" / kind).glob("*_cn_*/task.yaml")) if kind == "diagnosis" or "easy" in p.parent.name))
            self.assertEqual(expand(task, fixed=True), [task])
            folds = expand(task)
            if kind == "diagnosis":
                self.assertEqual(folds, [task])
                continue
            self.assertEqual([t.train[0] for t in folds], [date(2023, m, 1) for m in (1,4,7)])
            self.assertEqual(folds[0].train[1], date(2024,12,31))
            self.assertEqual(folds[2].validation, (date(2025,7,1),date(2025,12,31)))
            self.assertEqual(folds[1].test, (date(2025,10,1),date(2025,12,31)))
            self.assertEqual(folds[2].test[1], date(2026,3,31))
            self.assertEqual(len({t.id for t in folds}), 3)
            for t in folds:
                self.assertEqual(t.python_call_timeout_seconds, 300)
                self.assertEqual(t.research_deadline.date(), t.train[1])
                self.assertNotIn("walk_forward_fold", t.public_config())
                self.assertEqual(expand(t), [t])
            task.python_call_timeout_seconds = 900
            self.assertEqual(expand(task)[1].python_call_timeout_seconds, 900)
        legacy = Task.load(ROOT / "tests/tasks/factor/cn_001.yaml")
        self.assertEqual(expand(legacy), [legacy])

    def test_reference_cutoff_and_replay(self):
        base = ROOT / "Legacy/tasks/factor/factor_cn_5d_medium/task.yaml"
        task = Task.load(base, frozen_library=ROOT / "factor-library/research/mining-v1.json")
        for fold in expand(task):
            self.assertEqual(fold.reference_library.document["selected_through"], "2024-12-31")
            self.assertEqual(len(fold.reference_library.members), 25)
            self.assertEqual(fold.mining_rules.windows, (fold.test,))
            self.assertNotIn("across all three hidden quarters", instructions(fold))
            self.assertNotIn(str(fold.test[1]), instructions(fold))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                freeze(fold, path / fold.id)
                replay = Task.load(path / fold.id / "task.yaml")
                self.assertEqual(replay.reference_library.digest, fold.reference_library.digest)
                self.assertEqual(replay.test, fold.test)
        self.assertEqual(task.reference_library.document["selected_through"], "2025-03-31")
        with self.assertRaises(ValueError):
            Task.model_validate(dict(expand(task)[0].model_dump(), factor_library_path=task.factor_library_path))

    def test_equal_weight_complete_only(self):
        rows = [dict(task_id=f"sample_wf{i}", status="scored", primary_metric="sr",
                     metrics=dict(sr=v, sessions=10*i)) for i,v in enumerate((1.,-2.,7.),1)]
        self.assertEqual(aggregate(rows[::-1])[0]["score"], 2.)
        for invalid in (rows[:2], rows + rows[:1], [*rows[:2],dict(rows[2],status="timeout")],
                        [*rows[:2],dict(rows[2],snapshot_sha256="other")],
                        [*rows[:2],dict(rows[2],metrics={"sr":float("nan")})]):
            self.assertIsNone(aggregate(invalid)[0]["score"])
        self.assertEqual(len(aggregate(rows + [dict(r,model="b") for r in rows])), 2)
        mixed = [dict(r, research_mode=mode, metrics={"sr": value}) for r in rows
                 for mode, value in (("offline", 1.0), ("online", 2.0))]
        self.assertEqual({r["research_mode"]: r["score"] for r in aggregate(mixed)},
                         {"offline": 1.0, "online": 2.0})

    def test_harbor_repeats_use_the_frozen_group_configuration(self):
        from quant_bench.harbor.summary import refresh, summarize
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "group-001"
            manifest = {"groups": {job.name: {"repeats": 2, "budget": {}}}}
            (root / "experiment.json").write_text(json.dumps(manifest))
            for quarter in (1, 2, 3):
                for attempt in (0, 1):
                    trial = job / f"trial-{quarter}-{attempt}"
                    (trial / "verifier").mkdir(parents=True)
                    (trial / "config.json").write_text("{}")
                    result = dict(task_id=f"sample_wf{quarter}", status="scored", primary_metric="sr",
                                  metrics={"sr": quarter + 2 * attempt})
                    (trial / "verifier/result.json").write_text(json.dumps(result))
            refresh(root)
            result = summarize(job)["walk_forward"][0]
            self.assertEqual(result, json.loads((root / "summary.json").read_text())["groups"][job.name]["walk_forward"][0])
            self.assertEqual((result["quarters"], result["score"]), ([2., 3., 4.], 3.))
            (trial / "verifier/result.json").unlink()
            self.assertIsNone(summarize(job)["walk_forward"][0]["score"])

    def test_forecast_requires_one_recorded_rules_digest(self):
        rows = [dict(task_id=f"custom_wf{i}", evaluator="prediction-transfer-v1", status="scored",
                     primary_metric="rank_ic", rules_sha256="version-a", metrics={"rank_ic": 0.1 * i})
                for i in (1, 2, 3)]
        self.assertAlmostEqual(aggregate(rows)[0]["score"], 0.2)
        for digests in (["a", "b", "a"], ["a", None, "a"], [None] * 3, [""] * 3):
            with self.subTest(digests=digests):
                changed = [dict(r, rules_sha256=d) for r, d in zip(rows, digests)]
                result = aggregate(changed)[0]
                self.assertEqual(result["status"], "no_valid_score")
                self.assertIsNone(result["score"])
                self.assertEqual(result["quarters"], [r["metrics"]["rank_ic"] for r in rows])

        # Historical exports may contain only the primary metric and the digest.
        archived = [dict(r, evaluator=None, rules_sha256=str(i)) for i, r in enumerate(rows)]
        self.assertIsNone(aggregate(archived)[0]["score"])
        for evaluator in (None, "rank-mining-v2"):
            mining = [dict(r, evaluator=evaluator, metrics=dict(r["metrics"], residual_variance_ratio=0.4))
                      for r in archived]
            self.assertAlmostEqual(aggregate(mining)[0]["score"], 0.2)

    def test_incremental_scores_require_one_evaluator_version(self):
        for key in ("incremental_ic", "robust_incremental_ic"):
            rows = [dict(task_id=f"factor_wf{i}", evaluator="rank-mining-v3", status="scored",
                         primary_metric=key, wfo_penalty=.5, metrics={key: 0., "scenes": [
                             dict(group=g, incremental_ic=0.) for g in ("a", "b")]}) for i in (1, 2, 3)]
            self.assertEqual(aggregate(rows)[0]["score"], 0.)
            rows[0]["evaluator"] = "rank-mining-v2"
            self.assertIsNone(aggregate(rows)[0]["score"])

    def test_six_groups_one_penalty(self):
        key = "robust_incremental_ic"
        rows = [dict(task_id=f"hard_wf{i}", status="scored", primary_metric=key, wfo_penalty=.5,
                     metrics={key:v, "scenes":[dict(group=g, incremental_ic=v) for g in ("a","b")]})
                for i,v in enumerate((.01,.02,.06),1)]
        expected = .03 - .5 * np.std([.01,.02,.06])
        self.assertAlmostEqual(aggregate(rows)[0]["score"], expected)
        repeated = [dict(r, metrics={key: r["metrics"][key] + d,
                    "scenes": [dict(s, incremental_ic=s["incremental_ic"] + d) for s in r["metrics"]["scenes"]]})
                    for r in rows for d in (-.01, .01)]
        self.assertAlmostEqual(aggregate(repeated, repeats=2)[0]["score"], expected)
        rows[0]["metrics"]["scenes"].pop()
        self.assertIsNone(aggregate(rows)[0]["score"])


class MechanicalTests(unittest.TestCase):
    def test_pool_and_optimization(self):
        self.assertEqual(len(alpha158()),158)
        for expr in [*alpha158(), *grid()]:
            validate_expression(expr)
        gp = genetic_programming(len)
        self.assertEqual(gp, genetic_programming(len))
        self.assertGreater(len(gp), 30)
        for expr in gp:
            validate_expression(expr)
        self.assertNotEqual(gp, genetic_programming(lambda s: -len(s)))

    def test_train_and_validation_budgets(self):
        rng = np.random.default_rng(1207)
        index = pd.MultiIndex.from_product([list("ABCDEFGHIJ"),pd.bdate_range("2023-07-01",periods=260)],
                                           names=["symbol","date"])
        bars = pd.DataFrame(rng.uniform(1,2,(len(index),5)),index=index,
                            columns=["open","high","low","close","volume"])
        bars["vwap"] = (bars.open + bars.close) / 2
        labels = open_to_open_returns(bars,horizon=5)
        self.assertAlmostEqual(train_ic(labels,labels), 1.)
        self.assertAlmostEqual(train_ic(-labels,labels), -1.)
        path = list(ridge(bars,labels))
        self.assertEqual(len(path),8)
        self.assertNotEqual(path, list(ridge(bars,-labels)))
        for expr in path:
            validate_expression(expr)
        groups = shortlist(bars,labels)
        self.assertEqual(set(groups),set(METHODS))
        calls = []
        def score(expr):
            calls.append(expr)
            return None if len(calls)%5 == 0 else len(calls)
        select(groups,score)
        self.assertEqual(len(calls),20)
        for group in groups.values():
            self.assertEqual(len(group["shortlist"]),5)
            self.assertEqual(group["selected"], group["shortlist"][3]["source"])
        select(groups,lambda _: None)
        self.assertTrue(all(g["selected"] is None for g in groups.values()))


class VwapTests(unittest.TestCase):
    def test_vendor_consistency(self):
        from quant_bench.data.snapshot.verify import compare_raw_vwap as compare
        missing = pd.DataFrame(dict(symbol=list("ABCD"),date=pd.Timestamp("2024-03-01"),
                                    raw_open=10.,raw_high=11.,raw_low=9.,raw_close=10.,volume=200.))
        quotes = pd.DataFrame(dict(ts_code=list("ABC"),trade_date="20240301",open=10.,high=11.,low=9.,
                                   close=10.,vol=[200,220,200],amount=[2000.,2200.,2400.],vwap=[10.,10.,12.]))
        self.assertEqual(compare(missing, quotes).check.tolist(),
                         ["matched_for_review","volume_mismatch","review_trade_scope","missing"])
        with self.assertRaises(ValueError):
            compare(missing, pd.concat([quotes,quotes]))


class ReportTests(unittest.TestCase):
    def test_grouped_usage(self):
        from quant_bench.report import summarize_usage
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            group = root / "wfo-123"
            for i in range(3):
                path = group / f"trial{i}"
                path.mkdir(parents=True)
                (path/"result.json").write_text(json.dumps(dict(usage=25,usage_source="test")))
            (group/"walk-forward.json").write_text(json.dumps(dict(trials=[],walk_forward=[{"score":1.}])))
            for directory in (root, group):
                report = summarize_usage(directory,include_scores=True)
                self.assertEqual(report["runs_with_result"],3)
                self.assertEqual(report["usage_by_source"]["test"]["total_tokens"],75)
                self.assertEqual(report["walk_forward"][0]["score"],1.)
