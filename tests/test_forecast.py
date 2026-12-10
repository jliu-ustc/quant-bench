import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pandas as pd

from quant_bench.contracts import Task, CandidateError
from quant_bench.data.session import Session
from quant_bench.evaluation.prediction import cohort, evaluate, stream, rules_digest
from quant_bench.harbor import ROOT
from quant_bench.research.protocol import instructions
from quant_bench.walk_forward import expand


class ForecastTests(unittest.TestCase):
    def test_contracts(self):
        tasks = [Task.load(p) for p in (ROOT/"Legacy/tasks/prediction").glob("*/task.yaml")]
        self.assertEqual(len(tasks),12)
        self.assertEqual(sum(len(expand(t)) for t in tasks),36)
        for t in tasks:
            self.assertEqual((len(t.feature_library.columns),t.prediction_inputs),(158,"mixed"))
            self.assertEqual(t.timeout_seconds,8000)
            self.assertEqual(t.horizon,5 if "_5d_" in t.id else 1)
            prompt = instructions(t)
            self.assertIn("volume, vwap",prompt)
            self.assertIn(f"open(T+{t.horizon+1})",prompt)
            self.assertEqual("/data/baseline/train.py" in prompt,t.prediction_level=="easy")
            self.assertNotIn(str(t.test[0]),prompt)
            self.assertNotEqual(rules_digest(t),rules_digest(t.model_copy(update={"horizon":3})))

    def test_membership_is_stable_and_disjoint(self):
        task=Task.load(ROOT/"Legacy/tasks/prediction/prediction_us_5d_hard/task.yaml")
        symbols=[f"S{i}" for i in range(500)]
        store=Mock()
        store.calendar.return_value=pd.bdate_range("2023-01-01","2026-03-31")
        store.membership_panel.side_effect=lambda u,d,market: pd.DataFrame(True,index=d,columns=symbols)
        for fold in expand(task):
            session=Session(fold,None,lambda *a,**kw:None,snapshot_store=store)
            for stage in ("train","test","validation"):
                self.assertEqual(set(session.membership(stage)),
                                 {s for s in symbols if cohort(s) in {"train",stage}})
        self.assertTrue(300 < sum(cohort(s)=="train" for s in symbols) < 400)

    def test_custom_partition_matches_real_training_membership(self):
        from quant_bench.contracts import PredictionRules
        from quant_bench.evaluation.prediction import task_cohort
        task = Task.load(ROOT/"Legacy/tasks/prediction/prediction_us_5d_hard/task.yaml")
        task.prediction_rules = PredictionRules(cohort_seed="other", cohort_splits=(40, 60))
        symbols = [f"S{i}" for i in range(200)]
        store = Mock()
        store.calendar.return_value = pd.bdate_range(*task.train)
        store.membership_panel.side_effect = lambda u,d,market: pd.DataFrame(True,index=d,columns=symbols)
        session = Session(task, None, lambda *a,**kw:None, snapshot_store=store)
        trained = set(session.membership("train"))
        self.assertEqual(trained, {s for s in symbols if task_cohort(task, s) == "train"})
        self.assertTrue(trained.isdisjoint(s for s in symbols if task_cohort(task,s) == "test"))

    def test_causal_window_and_horizon(self):
        dates=pd.bdate_range("2025-01-01",periods=100,name="date")
        idx=pd.MultiIndex.from_product([["X","Y"],dates],names=["symbol","date"])
        panel=pd.DataFrame(dict(open=np.tile(np.arange(1.,101.),2),close=1.,in_universe=True),index=idx)
        batches=list(stream(panel,(dates[70],dates[-1]),panel[["open"]],5))
        self.assertEqual(len(batches),24)
        day, req, truth, data=batches[0]
        self.assertEqual(len(data),120*4)
        self.assertAlmostEqual(truth["X"],77/72-1)
        self.assertEqual(min(req["dates"]),str(dates[11].date()))
        for _, req, _, _ in batches:
            self.assertLessEqual(max(req["dates"]),req["as_of"])
            self.assertNotIn("y",req["cols"])
        self.assertEqual(len(batches[1][1]["dates"]),2)

    def test_only_unseen_counts(self):
        task=SimpleNamespace(prediction_level="hard")
        cols=[f"X{i}" for i in range(200)]
        y=pd.DataFrame(np.tile(np.arange(200.),(10,1)),columns=cols)
        pred=y.copy()
        for s in cols:
            if cohort(s)=="train":
                pred[s]*=-1
        stats=evaluate(task,"test",pred,y,y)
        self.assertAlmostEqual(stats["rank_ic"],1.)
        self.assertAlmostEqual(stats["generalization_gap"],-2.)
        pred.iloc[:2]=1.
        with self.assertRaises(CandidateError):
            evaluate(task,"test",pred,y,y)
