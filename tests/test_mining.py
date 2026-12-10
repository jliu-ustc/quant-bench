from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from quant_bench.contracts import CandidateError, Task
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation.factor.mining import (MiningStage, aggregate, project, scenario, tail_return,
                                           unit_ranks, validate_expression, rules_digest)
from quant_bench.research.protocol import instructions

ROOT = Path(__file__).resolve().parents[1]


def task(name="cn_5d_hard"):
    return Task.load(ROOT/"Legacy/tasks/factor"/("factor_"+name)/"task.yaml")


class MiningTest(unittest.TestCase):
    def test_matrix(self):
        files = sorted((ROOT/"Legacy/tasks/factor").glob("*/task.yaml"))
        self.assertEqual(len(files), 12)
        seen = set()
        for path in files:
            t = Task.load(path)
            seen.add((t.market, t.horizon, t.difficulty))
            prompt = instructions(t)
            self.assertIn(f"open(T+{1+t.horizon})", prompt)
            self.assertNotIn(str(t.test[1]), prompt)
            if t.horizon == 5:
                self.assertNotIn("open(T+2)", prompt)
            self.assertIn(t.primary_metric, prompt)
            if t.reference_library:
                self.assertGreaterEqual(len(t.reference_library.members), 6)
        self.assertEqual(len(seen), 12)

    def test_malformed_rules(self):
        t = task()
        for changes in [dict(mining_rules=None), dict(factor_library_path=None),
                        dict(universe="csi300"), dict(admission=t.train),
                        dict(mining_rules={**t.mining_rules.model_dump(), "windows":[t.test]})]:
            with self.assertRaises(ValueError):
                Task.model_validate({**t.model_dump(), **changes})
        digest = rules_digest(t)
        t.mining_rules.penalty = .4
        self.assertNotEqual(digest, rules_digest(t))

    def test_causality(self):
        dates = pd.bdate_range("2024-01-01", periods=21)
        idx = pd.MultiIndex.from_product([["A","B"],dates], names=["symbol","date"])
        p = pd.DataFrame({"open": np.arange(42)+1., "close": np.arange(42)+1., "in_universe":True},index=idx)
        p.loc[("A",dates[2]),"in_universe"] = False
        labels = open_to_open_returns(p,(dates[0].date(),dates[10].date()),horizon=5)
        self.assertEqual(len(labels),5)
        self.assertAlmostEqual(labels["A"].iloc[0], 7/2-1)
        self.assertTrue(np.isnan(labels["A"].iloc[2]))
        self.assertEqual(len(open_to_open_returns(p)),19)
        expr = "Mean(Delta($close,2),3)"
        before = formula(expr,p).iloc[:10]
        view = p.index.get_level_values("date") < dates[10]
        pd.testing.assert_frame_equal(before, formula(expr,p[view]))
        p.loc[~view,"close"] *= -3
        pd.testing.assert_frame_equal(before, formula(expr,p).iloc[:10])

    def test_input(self):
        for expr in ("7", "Ref($close,-1)", "$close,$volume", "[$close]", "open('x')", "$close;1", "Mean($close,0)"):
            with self.assertRaises(CandidateError):
                validate_expression(expr)

    def test_projection(self):
        rng = np.random.default_rng(7)
        x,y = unit_ranks(rng.normal(size=(2000,2))).T
        refs = np.column_stack((x, -x, x, np.zeros_like(x)))
        self.assertEqual(project(x,y,refs)[0],0.)
        self.assertEqual(project(-x,x,refs)[0],0.)
        self.assertGreater(project(y,y,refs)[0],.99)
        self.assertAlmostEqual(project(.8*x+.2*y,y,refs)[0], .2*project(y,y,refs)[0])

    def test_synthetic_signal_and_missingness(self):
        x = np.random.default_rng(10).normal(size=(24,300,3))
        f,g,noise = x.transpose(2,0,1)
        y = f + .4*g + .1*noise
        def score(v):
            return scenario(v,y,x[:,:,:1],np.ones_like(f,dtype=bool),100)[0]
        self.assertGreater(score(f)["rank_ic"],.8)
        self.assertEqual(score(f)["incremental_ic"],0)
        self.assertGreater(score(g)["incremental_ic"],.25)
        self.assertEqual(score(f*0)["valid_days"],0)
        g[:,:40] = np.nan
        self.assertEqual(score(g)["valid_days"],0)

    def test_auxiliary_and_penalty(self):
        # On 40 names the two extreme observations form each five-percent tail.
        distinct = np.arange(40, dtype=float)
        self.assertEqual(tail_return(distinct, distinct, True), 38.5)
        self.assertEqual(tail_return(distinct, distinct), .5)
        x = np.array([1,1,1,1,2,2])
        r = np.arange(6.)
        self.assertEqual(tail_return(x,r,True),4.5)
        self.assertEqual(tail_return(x[::-1],r[::-1],True),4.5)
        rows = [{"incremental_ic":x} for x in (.01,.02,.03)]
        self.assertAlmostEqual(aggregate(rows,.5), .02-.5*np.std([.01,.02,.03]))
        self.assertLess(aggregate(rows,.5),.02)

    def test_required_group_cannot_be_skipped(self):
        stage = MiningStage.__new__(MiningStage)
        stage.task = task()
        stage.stage = "test"
        stage.names = ["reference"]
        rng = np.random.default_rng(321)
        stage.labels = pd.DataFrame(rng.normal(size=(150, 300)))
        stage.refs = rng.normal(size=(150, 300, 1))
        stage.cuts = np.array_split(np.arange(150),3)
        left = np.broadcast_to(np.arange(300) < 150, (150,300))
        stage.masks = {"first":left,"second":~left}
        scores = stage.labels.copy()
        good = stage.score(scores)
        self.assertGreater(good["robust_incremental_ic"], .95)
        self.assertEqual(len(good["scenes"]),6)
        # Losing 20 of 300 scores passes globally, but fails within the first group.
        scores.iloc[:50,:20] = np.nan
        bad = stage.score(scores)
        self.assertIsNone(bad["robust_incremental_ic"])
        self.assertEqual(bad["eligibility"], "ineligible")
        self.assertIn("group first", bad["reasons"][0])
