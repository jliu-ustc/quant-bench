"""Acceptance checks for Harbor's daily task contracts, including real offline containers."""
import json
import os
from unittest.mock import patch
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
import yaml

from quant_bench.contracts import Task, CandidateError
from quant_bench.data.session import Session
from quant_bench.evaluation.portfolio import backtest as portfolio
from quant_bench.evaluation.portfolio.controls import allocate
from ridge_reference import ridge_signals
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation import score_submission
from quant_bench.evaluation.prediction import prediction_metrics, score_bundle
from quant_bench.evaluation.portfolio.allocation import strategy_process
from quant_bench.harbor import package_config, package_id
from quant_bench.research.protocol import instructions
from quant_bench.runner import Run

from harbor_matrix import FACTOR, PREDICT, RANKED, ROOT, source



def equal_weight(day, account, limits, signals):
    return allocate("equal", day, None, account, limits, signals)

def sample(kind="end_to_end"):
    if kind == "diagnosis":
        return Task.load(next((ROOT / "tasks/diagnosis").glob("*/task.yaml")))
    return Task.load(ROOT / "tests/fixtures/daily" / kind / "fixture.yaml")


def fixture(task):
    dates = pd.DatetimeIndex([*pd.bdate_range("2025-02-03", periods=35),
                              *pd.bdate_range("2025-04-01", periods=11),
                              *pd.bdate_range("2025-07-01", periods=12)], name="date")
    index = pd.MultiIndex.from_product([task.universe, dates], names=["symbol", "date"])
    rng = np.random.default_rng(42)
    prices = rng.uniform(10, 11, len(index))
    close = prices * rng.uniform(.99, 1.01, len(index))
    return pd.DataFrame(dict(open=prices, close=close, low=prices*.98, high=prices*1.02,
                             volume=rng.integers(1, 100, len(index))), index=index).sort_index()


def set_prices(session, panel):
    for stage in session.task.periods:
        start, end = getattr(session.task, stage)
        session.partitions[stage] = panel.loc[panel.index.get_level_values("date").date >= start].loc[
            lambda x: x.index.get_level_values("date").date <= end]


class DailyContracts(unittest.TestCase):
    def test_published_matrix_and_defaults(self):
        from quant_bench.harbor.matrix import public_package
        paths = sorted((ROOT / "tasks").glob("*/*/task.yaml"))
        self.assertEqual(len(paths), 70)
        with tempfile.TemporaryDirectory() as tmp:
            for path in paths:
                task = Task.load(path)
                folder = Path(tmp) / task.id
                public_package(task, folder)
                self.assertEqual(package_id(folder), task.id)
                public = (folder / "instruction.md").read_text()
                self.assertEqual(public, instructions(task))
                self.assertNotIn(str(task.test[0]), public)
                self.assertEqual(package_config(folder)["verifier"]["timeout_sec"], task.grading_seconds + 120)

    def test_metadata_visibility_uses_local_sessions(self):
        from datetime import date
        from quant_bench.data.snapshot.store import metadata_through
        rows = pd.DataFrame([dict(market=market,symbol=symbol,list_date=date(2019,1,2),
                                  effective_date=date(2025,3,31), delist_date=None,
                                  available_at="2025-04-01T01:00:00+00:00")
                             for market,symbol in [("cn","sh600000"),("us","AAPL")]])
        self.assertEqual(list(metadata_through(rows,date(2025,3,31)).symbol),["AAPL"])
        self.assertEqual(len(metadata_through(rows,date(2025,4,1))), 2)

    def test_labels_units_and_control_causality(self):
        task = sample()
        panel = fixture(task)
        truth = open_to_open_returns(panel, task.test)
        opens = panel.open.unstack("symbol").loc["2025-07"]
        self.assertEqual(len(truth), len(opens)-2)
        pd.testing.assert_series_equal(truth.iloc[0], opens.iloc[2]/opens.iloc[1]-1, check_names=False)
        stats = prediction_metrics(truth+.001, truth)
        self.assertAlmostEqual(stats["mse"], .000001)
        self.assertAlmostEqual(stats["rmse_bps"], 10)
        self.assertAlmostEqual(stats["mse_bps2"], 100)
        entries = [{"name":"reversal","source":FACTOR}]
        before = ridge_signals(panel, entries, task.train, task.test)
        panel.loc[panel.index.get_level_values("date") >= truth.index[4], ["open","close"]] *= 1.6
        after = ridge_signals(panel, entries, task.train, task.test)
        pd.testing.assert_frame_equal(before.iloc[:4], after.iloc[:4])

    def test_no_signal_and_terminal_open(self):
        task = sample("portfolio")
        panel = fixture(task)
        dates = panel.open.unstack("symbol").loc["2025-07"].index
        history = []
        def decide(day, account, rules, signals):
            self.assertIsNone(signals)
            history.append((day,account))
            return equal_weight(day,account,rules,signals)
        panel.loc[(task.universe[0], dates[1]), "volume"] = 0
        result = portfolio.score(decide, panel, task.test, task.portfolio)
        self.assertEqual(history[1][1]["fills"][task.universe[0]], 0)
        self.assertEqual(history[-1][0], dates[-3])
        self.assertEqual(result["sessions"], len(dates)-2)
        self.assertGreater(result["fees"], 0)
        panel.loc[panel.index.get_level_values("date") == dates[-1],"close"] *= 5
        self.assertEqual(portfolio.score(decide, panel, task.test, task.portfolio), result)
        state = {"weights":{"stock":.17}}
        portfolio._targets({"stock":.17}, state, ["stock"], np.array([.17]), task.portfolio, drift=True)
        with self.assertRaises(CandidateError):
            portfolio._targets({"stock":.18}, state, ["stock"], np.array([.17]), task.portfolio, drift=True)


@unittest.skipUnless(os.getenv("QUANT_BENCH_DOCKER_TESTS") == "1", "requires Docker")
class ContainerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.task = sample().model_copy(update={"difficulty":"hard"})
        self.panel = fixture(self.task).assign(in_universe=True)
        self.session = Session(self.task, None, lambda *a, **k: None)
        set_prices(self.session, self.panel)
        self.image = os.getenv("QUANT_BENCH_IMAGE_V2", "quant-bench-research:2")

    def test_daily_identity_and_future_changes(self):
        bundle = self.tmp/"submission"
        for path in (bundle/"portfolio", bundle/"model"):
            path.mkdir(parents=True)
            path.chmod(0o755)
        (bundle/"factors.json").write_text(json.dumps({"factors":[{"name":"rev5","source":FACTOR}]}))
        (bundle/"portfolio/strategy.py").write_text(RANKED.replace("w = portfolio", "assert history.date.max() == as_of_date\n    w = portfolio"))
        (bundle/"model/predict.py").write_text(PREDICT.replace('today.open.astype("float32") / today.close.astype("float32") - 1', 'today.rev5*.001'))
        a, b, c = (self.tmp/k for k in "abc")
        for path in (a,b,c):
            path.mkdir()
        self.enterContext(patch("quant_bench.evaluation.end_to_end.reference", return_value=
                               self.panel.close.unstack("symbol").pct_change().fillna(0)))
        first = score_submission(self.task, self.session, bundle, self.image, "test", output=a)
        expected = formula(FACTOR, self.panel)
        rows = pd.read_parquet(a/"factors.parquet").pivot(index="date", columns="symbol", values="rev5")
        pd.testing.assert_frame_equal(rows, expected.reindex_like(rows), check_names=False)
        features = self.panel.join(expected.rename_axis(columns="symbol").T.stack().rename("rev5"))
        model, signals = score_bundle(self.task, self.session, bundle/"model", self.image, "test", 90,
                                      features=features, return_signals=True, output=b)
        self.assertEqual(first["model"].keys(), model.keys())
        for metric,value in model.items():
            if value is None:
                self.assertIsNone(first["model"][metric])
            else:
                np.testing.assert_allclose(first["model"][metric], value, rtol=1e-7, atol=1e-12)
        with strategy_process(self.image, bundle/"portfolio", self.panel, time.monotonic()+90, 15) as decide:
            separate = portfolio.score(decide,self.panel,self.task.test,self.task.portfolio,signals=signals,output=b)
        self.assertEqual(first["sr"], separate["sr"])
        cutoff = rows.index[5]
        self.panel.loc[self.panel.index.get_level_values("date") >= cutoff, ["open","close"]] *= 1.8
        set_prices(self.session, self.panel)
        score_submission(self.task, self.session, bundle, self.image, "test", output=c)
        for name in ("signals","trades","nav","factors"):
            def table(folder):
                return pd.read_parquet(folder/(name+".parquet"))
            baseline = table(a)
            if name != "factors":
                pd.testing.assert_frame_equal(baseline,table(b),rtol=1e-6,atol=1e-10,check_dtype=False)
            key = "execution_date" if name=="trades" else "date"
            pd.testing.assert_frame_equal(baseline.loc[baseline[key]<cutoff],table(c).loc[lambda df: df[key]<cutoff])

    def test_staged_budget_direct_freeze(self):
        task = self.task.model_copy(update={"max_trials":4,"max_python_calls":1})
        run = Run(task, None, self.tmp)
        self.addCleanup(run.close)
        set_prices(run.session,self.panel)
        self.enterContext(patch("quant_bench.evaluation.end_to_end.reference", return_value=
                               self.panel.close.unstack("symbol").pct_change().fillna(0)))
        code = source("end_to_end","cn")
        reply = run.dispatch("run_python",{"source":code},"build")
        self.assertEqual(reply["exit_code"], 0, reply)
        self.assertEqual(reply, run.dispatch("run_python",{"source":code},"build"))
        with self.assertRaises(CandidateError):
            run.dispatch("run_python",{"source":code},"again")
        for n, stage in enumerate(("factor","prediction","portfolio","full")):
            result = run.dispatch("trial",{"stage":stage,"bundle_dir":"submission"},stage)
            self.assertEqual(result["status"], "ok",result)
            self.assertEqual(result["remaining"], 3-n)
            detail_path = result["details_path"]
            self.assertEqual(detail_path, f"/reports/trials/{n+1}.json")
            details = json.loads((run.report.path / detail_path.lstrip("/")).read_text())
            summary = result["metrics"]
            self.assertNotIn("factors", summary)
            self.assertNotIn("correlations", summary)
            if stage != "portfolio":
                self.assertEqual(summary["factor_count"], len(details["factors"]))
                self.assertEqual(summary["factor_pair_count"], len(details["correlations"]))
            if stage in ("prediction", "full"):
                self.assertEqual(summary["model"]["rank_ic"], details["model"]["rank_ic"])
            if stage in ("portfolio", "full"):
                self.assertEqual(summary["sr"], details["sr"])
        with self.assertRaises(CandidateError):
            run.dispatch("trial", {"bundle_dir":"submission"},"extra")
        with self.assertRaises(CandidateError):
            run.dispatch("submit_final", {"candidate":1},"partial")
        run.dispatch("submit_final", {"bundle_dir":"submission"},"direct")
        self.assertEqual(run.final["candidate"], 0)

    def test_audit_public_trial_and_concurrent_workspaces(self):
        from test_diagnosis import one
        task = one("logic").model_copy(update={"universe":self.task.universe, "train":self.task.train})
        first, second = (Run(task, None, self.tmp/name) for name in ("first","second"))
        for run in (first, second):
            self.addCleanup(run.close)
            set_prices(run.session, self.panel)
        program = """from pathlib import Path
import json
p = Path('submission')
p.mkdir()
(p/'diagnosis.json').write_text(json.dumps({'verdict':'clean'}))
assert {x.name for x in Path('/data/baseline').iterdir()} == {'training.log','strategy.py','features.py'}
"""
        work = first.dispatch("run_python", {"source":program}, "build")
        self.assertEqual(work["exit_code"], 0, work)
        other = second.dispatch("run_python", {"source":"from pathlib import Path\nassert not Path('submission').exists()"}, "build")
        self.assertEqual(other["exit_code"], 0, other)
        self.assertNotEqual(first.research.name,second.research.name)
        self.assertFalse(second.finish("agent_exit_1")["submitted"])
        feedback = first.dispatch("trial",{"bundle_dir":"submission"},"test")
        self.assertEqual(feedback["status"], "ok", feedback)
        self.assertTrue(set(feedback["metrics"]) <= {"legal", "format_ok", "public_weights"})
        first.dispatch("submit_final",{"candidate":1},"freeze")
        self.assertTrue(first.finish("completed")["submitted"])
        self.assertFalse((first.report.path / "verifier/result.json").exists())

    def test_model_and_total_time_limits(self):
        model = self.tmp/"model"
        model.mkdir(mode=0o755)
        (model/"predict.py").write_text("def predict(*a):\n    while True: pass\n")
        task = sample("prediction").model_copy(update={"model_step_seconds":1})
        with self.assertRaisesRegex(CandidateError, "time limit"):
            score_bundle(task,self.session,model,self.image,"test",60,features=self.panel)
        with self.assertRaisesRegex(CandidateError, "time limit"):
            with strategy_process(self.image,model,self.panel,time.monotonic()-1,1):
                self.fail("started after deadline")

    def test_diagnosis_permissions_and_reference_tools(self):
        from quant_bench.research.gateway.mcp_server import build_server
        import asyncio
        from test_diagnosis import one
        task = one("logic").model_copy(update={"universe":self.task.universe, "train":self.task.train})
        run = Run(task,None,self.tmp/"diagnosis")
        self.addCleanup(run.close)
        for stage in ("prediction", "factor"):
            with self.assertRaisesRegex(CandidateError, "stage disabled"):
                run.dispatch("trial",{"stage":stage, "bundle_dir":"submission"},stage)
        model = Run(sample("prediction"),None,self.tmp/"model")
        self.addCleanup(model.close)
        tools = asyncio.run(build_server(model).list_tools())
        self.assertIn("list_reference_factors", {t.name for t in tools})
        self.assertTrue(model.dispatch("list_reference_factors",{"limit":1},"lib"))

    def test_solver_libraries_and_decision_timeout(self):
        run = Run(sample("portfolio"), None, self.tmp)
        self.addCleanup(run.close)
        set_prices(run.session,self.panel)
        reply = run.dispatch("run_python",{"source":SOLVERS},"solvers")
        self.assertEqual(reply["exit_code"], 0, reply)
        bundle=self.tmp/"hang"
        bundle.mkdir(mode=0o755)
        (bundle/"strategy.py").write_text("def compute_weights(*args):\n    while True: pass\n")
        with strategy_process(self.image,bundle,self.panel,time.monotonic()+30,1) as decide:
            with self.assertRaisesRegex(CandidateError, "time limit"):
                decide(pd.Timestamp("2025-07-01"),{}, {}, None)


SOLVERS = """
import numpy as np, cvxpy as cp, torch, lightgbm, xgboost
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
assert minimize(lambda x:x[0]**2,[1.]).success
x = cp.Variable(3)
problem = cp.Problem(cp.Minimize(cp.sum_squares(x)), [cp.sum(x)==1, x>=0])
for solver in ['CLARABEL','OSQP','SCS']:
    problem.solve(solver=solver)
    assert np.max(abs(x.value-1/3)) < .0001
a=np.arange(100.).reshape(50,2)
for model in [Ridge(),lightgbm.LGBMRegressor(n_estimators=2,verbosity=-1,n_jobs=1),
              xgboost.XGBRegressor(n_estimators=2,n_jobs=1)]:
    assert np.isfinite(model.fit(a,a[:,0]).predict(a)).all()
assert torch.ones(2).sum().item()==2
"""
