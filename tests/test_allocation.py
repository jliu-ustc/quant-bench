import os
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from quant_bench.contracts import Task
from quant_bench.evaluation.portfolio.allocation import AllocationMonitor, RiskHistory
from quant_bench.evaluation.portfolio.controls import allocate
from quant_bench.evaluation.portfolio.allocation import build
from quant_bench.evaluation.portfolio.backtest import score
from quant_bench.evaluation.drivers.portfolio_risk import ANNUAL_SESSIONS, SHRINKAGE, RiskEstimate, fit_risk
from quant_bench.walk_forward import aggregate, expand


def market(days=95):
    dates = pd.bdate_range("2024-01-02", periods=days)
    rng = np.random.default_rng(52)
    common = rng.normal(0,.01,days)
    fields = {}
    for symbol in ("A","B","C","D"):
        price = 100*np.exp(np.cumsum(common + rng.normal(0,.005,days)))
        fields[symbol] = pd.DataFrame(dict(open=price,raw_open=price,close=price,in_universe=True,volume=1e8),index=dates)
    return pd.concat(fields,names=["symbol","date"]), dates


class AllocationTests(unittest.TestCase):
    def test_trial_applies_each_quarter_allowance_independently(self):
        from unittest.mock import patch
        from quant_bench.evaluation.portfolio.allocation import score_trial
        task = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_hard/task.yaml")
        windows = []
        def evaluate(contract, session, bundle, image, stage, deadline):
            windows.append(tuple(map(str, contract.validation)))
            compliant = len(windows) == 1
            return dict(portfolio_utility=.04 if compliant else 0., raw_utility=.04, risk_qualified=compliant)
        with patch("quant_bench.evaluation.portfolio.allocation.score_portfolio", side_effect=evaluate):
            out = score_trial(task, None, None, None, float("inf"))
        self.assertEqual(windows, [("2025-01-01", "2025-03-31"), ("2025-04-01", "2025-06-30")])
        self.assertAlmostEqual(out["portfolio_utility"], .02)
        self.assertAlmostEqual(out["raw_utility"], .04)

    def test_catalog_and_equal_weight_wfo(self):
        paths = sorted(Path("Legacy/tasks/portfolio").glob("*/task.yaml"))
        self.assertEqual(len(paths),12)
        for path in paths:
            task = Task.load(path)
            folds = expand(task)
            self.assertEqual(len(folds), 3)
            self.assertEqual(task.primary_metric,"portfolio_utility")
            rows = [dict(task_id=t.id, status="scored", snapshot_sha256="data", primary_metric=t.primary_metric,
                         metrics={t.primary_metric:v, "risk_qualified":i!=1}) for i,(t,v) in enumerate(zip(folds,[.04,0.,-.01]))]
            self.assertAlmostEqual(aggregate(rows)[0]["score"],.01)
        old = Task.load("tests/fixtures/daily/portfolio/fixture.yaml")
        self.assertEqual(old.primary_metric,"sr")
        self.assertNotIn("allocation_rules",old.public_config())

    def test_fixed_lists_shared_across_horizons_and_windows(self):
        from quant_bench.grading import evaluator_digest
        from quant_bench.research.protocol import daily_contract
        for market in ("cn", "us"):
            tasks = [Task.load(f"Legacy/tasks/portfolio/portfolio_{market}_{h}d_easy/task.yaml") for h in (1, 5)]
            names = tasks[0].universe
            self.assertEqual(len(set(names)), 25)
            for task in tasks:
                self.assertTrue(task.fixed_holdings)
                self.assertIn(", ".join(names), daily_contract(task))
                for fold in expand(task):
                    self.assertEqual(fold.universe, names)
            task = tasks[0]
            for invalid in (names[:-1], names[:-1] + names[:1], "sp500"):
                with self.assertRaises(ValueError):
                    Task.model_validate(task.model_dump() | {"universe": invalid})
            other = "sh688999" if market == "cn" else "NEW"
            changed = Task.model_validate(task.model_dump() | {"universe": names[:-1] + [other]})
            self.assertNotEqual(evaluator_digest(changed), evaluator_digest(task))

    def test_fixed_list_reads_bars_by_code_including_halted_day(self):
        from unittest.mock import Mock
        from quant_bench.evaluation.portfolio import FixedHoldingsSession
        from quant_bench.evaluation.portfolio.allocation import allocation_inputs
        task = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_easy/task.yaml")
        dates = pd.bdate_range(task.train[0], periods=4)
        row_index = pd.MultiIndex.from_product([task.universe, dates], names=["symbol", "date"])
        bars = pd.DataFrame({"close": 100.}, index=row_index)
        bars.loc[(task.universe[0], dates[1]), "close"] = np.nan
        store = Mock()
        store.calendar.return_value = dates
        store.load_market_panels.return_value = (bars, None)
        session = FixedHoldingsSession(task, None, lambda *args, **kw: None, snapshot_store=store)
        required, signals = allocation_inputs(task, session.partition("train"))
        store.membership_panel.assert_not_called()
        self.assertEqual(store.load_market_panels.call_args.args[0], task.universe)
        self.assertEqual(set(required), set(task.universe))
        self.assertTrue(required.all().all())
        self.assertIsNone(signals)

    def test_shrinkage_agrees_with_dense_matrix_and_preserves_stock_sleeve(self):
        rng = np.random.default_rng(31)
        m = rng.normal(0,.01,60)
        x = m[:,None]*np.array([.8,1.,1.4]) + rng.normal(0,.005,(60,3))
        names = ["A","B","C"]
        result = fit_risk(names,np.ones(3,dtype=bool),x,m)
        beta = (m-m.mean()) @ (x-x.mean(0)) / ((m-m.mean()) @ (m-m.mean()))
        residuals = x - np.outer(m,beta)
        target = np.outer(beta,beta)*m.var(ddof=1) + np.diag(residuals.var(0,ddof=1))
        covariance = (1-SHRINKAGE)*np.cov(x.T) + SHRINKAGE*target
        w = np.array([.8,.2,0.]); a = w-1/3
        expected = 100*np.sqrt(ANNUAL_SESSIONS*(a @ covariance @ a))
        self.assertAlmostEqual(result(dict(zip(names,w))),expected,places=10)
        self.assertAlmostEqual(RiskEstimate.unpack(result.packet())(dict(zip(names,.4*w))),expected)
        self.assertAlmostEqual(result(dict.fromkeys(names,1/3)),0)
        self.assertIsNone(result({}))
        self.assertAlmostEqual(result.candidate({"A": .6, "B": .4}, {"C": .2}),
                               result({"A": .48, "B": .32, "C": .2}))
        with self.assertRaises(ValueError):
            result({"unknown":1})

    def test_time_consistency_new_entrant_and_pending_exit(self):
        panel,dates = market()
        day = dates[-12]
        panel.loc[("D",slice(None,day)),["open","close"]] = np.nan
        panel.loc[("A",day),"in_universe"] = False
        risk = RiskHistory(panel)
        held = np.array([True,False,False,False])
        model,_ = risk.model(day,day,held)
        self.assertEqual(model.benchmark[0],0)
        self.assertGreater(model({"D":.3}),0.)
        changed = panel.copy()
        changed.loc[changed.index.get_level_values("date")>day,"close"] *= 1.7
        after,_ = RiskHistory(changed).model(day,day,held)
        self.assertEqual(model.packet(),after.packet())
        task = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_easy/task.yaml")
        public = AllocationMonitor(task, panel).constraints(day, {}, {})
        self.assertEqual(public["market_dates"][-1], str(day.date()))
        self.assertIsNone(public["annual_volatility"]["D"])
        self.assertGreater(public["annual_volatility"]["B"], 0)
        self.assertNotIn("A", public["annual_volatility"])

    def test_actual_fill_risk_and_turnover_limits(self):
        panel, dates = market()
        t = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_hard/task.yaml")
        t.portfolio.max_weight = 1.
        t.portfolio.max_turnover = 2.
        start = dates[70]
        # First decision buys only A. Next decision wants the benchmark, but A is halted.
        panel.loc[("A",dates[72]),"volume"] = 0.
        obs = AllocationMonitor(t,panel)
        def strategy(day,state,rules,signals):
            return {"A":1.} if day==start else {s:.25 for s in state["weights"]}
        with tempfile.TemporaryDirectory() as folder:
            result=score(strategy,panel,(start,dates[74]),t.portfolio,monitor=obs,output=Path(folder))
            daily = pd.read_parquet(Path(folder)/"allocation-risk.parquet").set_index("execution_date")
            self.assertGreater(daily.loc[dates[72],"tracking_error_pp"],0.01)
            self.assertGreater(result["fees"],0)
        state = dict(weights={"A":.2,"B":.2,"C":0.},cash=.6)
        rules = dict(max_weight=.5,max_turnover=.1)
        weights = allocate("rank",str(start),None,state,rules,dict(A=0,B=1,C=2))
        self.assertAlmostEqual(sum(abs(w-state["weights"][s]) for s,w in weights.items()),.1)

    def test_quarter_gate_cash_and_negative_utility(self):
        t = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_hard/task.yaml")
        bars,_ = market()
        monitor = AllocationMonitor(t,bars)
        t.allocation_rules.quarterly_allowance = .7
        monitor.rows = [(1,1.,3.,.5),(2,1.,3.,.2)]
        legal = monitor.result([100,101,102],None)
        self.assertTrue(legal["risk_qualified"])
        monitor.rows.append((3,1.,3.,.001))
        clipped = monitor.result([100,101,102],None)
        self.assertFalse(clipped["risk_qualified"])
        self.assertGreater(clipped["raw_utility"],0)
        self.assertEqual(clipped["portfolio_utility"],0.)
        loss = monitor.result([100,99,98],None)
        self.assertLess(loss["portfolio_utility"],0.)
        self.assertEqual(loss["portfolio_utility"],loss["raw_utility"])
        monitor.rows=[(1,0,None,0.)]
        self.assertEqual(monitor.result([100,100,100],None)["portfolio_utility"],0)

    def test_list_rank_and_unassisted_inputs_follow_decision_date(self):
        from quant_bench.evaluation.portfolio.allocation import allocation_inputs
        from quant_bench.contracts import CandidateError
        bars, dates = market()
        task = Task.load("Legacy/tasks/portfolio/portfolio_us_5d_easy/task.yaml")
        # Frozen symbol_order packages still use the original daily constituent rule.
        task = Task.model_validate(task.model_dump() | {
            "universe": "sp500", "holding_list": {"method": "symbol_order", "count": 2, "minimum_weight": .01}})
        bars.loc[("A", dates[40]), "in_universe"] = False
        required, ranks = allocation_inputs(task, bars)
        self.assertIsNone(ranks)
        self.assertEqual(list(required.columns[required.loc[dates[40]]]), ["B", "C"])
        bounds = (dates[35].date(), dates[48].date())
        def run(strategy):
            return score(strategy, bars, bounds, task.portfolio, holding_list=required,
                         minimum_weight=.01, rebalance_every=task.rebalance_sessions)
        with self.assertRaises(CandidateError):
            run(lambda *args: {})
        with self.assertRaises(CandidateError):
            run(lambda *args: {"D": .02})
        observed = []
        def legal(day, state, rules, signals):
            observed.append(day)
            return dict.fromkeys(state["weights"], .02)
        run(legal)
        self.assertEqual(observed, list(dates[[35,40,45]]))
        task = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_medium/task.yaml")
        _, ranks = allocation_inputs(task,bars)
        self.assertTrue(ranks.iloc[:20].isna().all().all())
        changed = bars.copy()
        changed.loc[changed.index.get_level_values("date") > dates[40], "close"] = 900
        pd.testing.assert_frame_equal(allocation_inputs(task, changed)[1].loc[:dates[40]], ranks.loc[:dates[40]])
        self.assertEqual(allocation_inputs(Task.load("Legacy/tasks/portfolio/portfolio_us_1d_hard/task.yaml"), bars), (None,None))

    @unittest.skipUnless(os.getenv("QUANT_BENCH_DOCKER_TESTS") == "1", "requires Docker")
    def test_both_markets_grade_each_input_contract_in_docker(self):
        from quant_bench.evaluation import score_submission
        bars, dates = market()
        bars = bars.assign(high=bars.close*1.01, low=bars.close*.99)
        bounds = dates[70].date(), dates[82].date()
        for market_name in ("cn", "us"):
            for level in ("easy", "medium", "hard"):
                with self.subTest(market=market_name, difficulty=level):
                    task = Task.load(f"Legacy/tasks/portfolio/portfolio_{market_name}_5d_{level}/task.yaml")
                    task.validation = bounds
                    task.test = bounds
                    session = SimpleNamespace(history=lambda stage: bars, confirmed_open_halt=None)
                    folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
                    folder.chmod(0o755)
                    check = ("assert signals and min(signals.values()) == 1"
                             if level == "medium" else "assert signals is None")
                    (folder/"strategy.py").write_text(
                        "def compute_weights(as_of_date,history,portfolio,constraints,signals=None):\n"
                        f"    {check}\n    return dict.fromkeys(portfolio['weights'], 0.02)\n")
                    for stage in ("validation", "test"):
                        result = score_submission(task, session, folder, "quant-bench-research:2", stage)
                        self.assertTrue(np.isfinite(result["portfolio_utility"]))
                        self.assertTrue(np.isfinite(result["benchmark_utility"]))

    def test_signal_train_embargo_and_full_tail(self):
        panel,dates=market(190)
        task=Task.load("Legacy/tasks/portfolio/portfolio_us_5d_easy/task.yaml")
        task.train=(dates[0].date(),dates[124].date())
        task.validation=(dates[125].date(),dates[-1].date())
        session=SimpleNamespace(task=task,history=lambda stage:panel)
        rng=np.random.default_rng(3)
        features=pd.DataFrame(rng.normal(size=(len(panel),164)),index=panel.index,columns=[f"x{i}" for i in range(164)])
        first=build(session,"train",features)
        self.assertTrue(first.loc[:"2024-03-31"].isna().all().all())
        day=first.loc["2024-04-01":].index[0]
        panel.loc[panel.index.get_level_values("date")>=day,"open"] *= 1.1
        pd.testing.assert_series_equal(first.loc[day],build(session,"train",features).loc[day])
        out=build(session,"validation",features)
        self.assertEqual(out.index[-1],dates[-1])
        self.assertTrue(np.isfinite(out.to_numpy()).all())

