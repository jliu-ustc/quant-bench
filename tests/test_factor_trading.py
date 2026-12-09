"""Regression checks for holding-period diagnostics and horizon plumbing."""
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import pandas as pd

from quant_bench.contracts import Trading
from quant_bench.data.session import Session
from ridge_reference import ridge_signals
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation import score_submission
from quant_bench.evaluation.portfolio.backtest import score
from quant_bench.evaluation.prediction import batches
from quant_bench.research.protocol import instructions
from quant_bench.evaluation.factor.mining import portfolio_returns
from test_v3 import fixture, sample, set_prices


class HoldingPeriodTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2025-01-02", periods=13)
        self.period = (self.dates[0].date(), self.dates[-1].date())
        self.rules = Trading(initial_cash=100., max_weight=1., max_turnover=2., buy_fee=0., sell_fee=0.)
        idx = pd.MultiIndex.from_product([list("abcdefghij"), self.dates], names=["symbol","date"])
        self.panel = pd.DataFrame({"open":10., "close":10., "volume":100., "in_universe":True}, index=idx)

    def test_holding_means_no_gap_rebalance(self):
        self.panel.loc[("a", self.dates[2]), "open"] = 20.
        calls = []
        def decide(day, state, limits, signal):
            calls.append(day)
            return {"a":.5, "b":.5}
        r = score(decide, self.panel, self.period, self.rules,  rebalance_every=5)
        self.assertEqual(calls, list(self.dates[:11:5]))
        self.assertAlmostEqual(r["mean_turnover"], 1/11)
        self.assertAlmostEqual(r["arr"], 0.)
        daily = score(decide, self.panel, self.period, self.rules)
        self.assertGreater(daily["mean_turnover"], r["mean_turnover"])
        for cadence in (True, 1.5, 0, -1):
            with self.assertRaises(ValueError):
                score(decide, self.panel, self.period, self.rules,  rebalance_every=cadence)

    def test_forced_exit_during_hold_retries_on_next_session(self):
        self.panel.loc[("a",slice(self.dates[2],None)), "in_universe"] = False
        self.panel.loc[("a",self.dates[2]), "volume"] = 0
        self.panel.loc[("a",self.dates[3]), "open"] = 12.
        def decide(day, state, limits, signal):
            if day == self.dates[0]:
                return {"a":1.}
            self.assertAlmostEqual(state["cash"], 120.)
            return {}
        r = score(decide, self.panel, self.period, self.rules,  rebalance_every=5)
        self.assertAlmostEqual(r["mean_turnover"], 2/11)
        self.assertEqual(r["unliquidated_exits"], {})

    def test_cost_matched_benchmark_and_reports(self):
        session = SimpleNamespace(task=SimpleNamespace(portfolio=self.rules), history=lambda _: self.panel,
                                  confirmed_open_halt=None)
        task = SimpleNamespace(horizon=5, mining_rules=SimpleNamespace(windows=(self.period,)))
        # All names start at 10. Only one of the two selected names doubles.
        self.panel.loc[("a",slice(self.dates[2],None)), ["open","close"]] = 20.
        row, = portfolio_returns(session, task, "$close")
        for r in (row, row["five_day"]):
            self.assertEqual(r["rebalance_every"], r["benchmark"]["rebalance_every"])
            self.assertAlmostEqual(r["net_return"], .5)
            self.assertAlmostEqual(r["benchmark"]["net_return"], .1)
            self.assertAlmostEqual(r["active_return"], .4)
        task.horizon = 1
        one, = portfolio_returns(session, task, "$close")
        self.assertNotIn("five_day", one)



class HorizonTest(unittest.TestCase):
    def setUp(self):
        # Exercise a prospective five-day task without loosening the published YAML contract.
        self.task = sample("end_to_end").model_copy(update={"horizon":5})
        self.panel = fixture(self.task)
        self.session = Session(self.task, None, lambda *a, **k: None)
        set_prices(self.session, self.panel)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.entries = [{"name":"level", "source":"$close"}]
        (self.root/"factors.json").write_text(json.dumps({"factors":self.entries}))

    def test_labels_and_private_factor_windows(self):
        self.assertIn("open(T+6)", instructions(self.task))
        for stage in ("validation", "test"):
            bounds = getattr(self.task, stage)
            opens = self.panel.open.unstack("symbol").loc[str(bounds[0]):str(bounds[1])]
            rows = list(batches(self.panel, bounds, horizon=5))
            self.assertEqual(len(rows),len(opens)-6)
            pd.testing.assert_series_equal(rows[0][2], opens.iloc[6]/opens.iloc[1]-1, check_names=False)
            self.assertEqual(len(list(batches(self.panel, bounds))), len(opens)-2)
            self.assertTrue(all(r["date"]<=req["as_of"] for _,req,_ in rows for r in req["rows"]))
            from quant_bench.evaluation.end_to_end import private_factors
            import time
            _, stats = private_factors(self.root/"factors.json",self.panel,bounds,None,time.monotonic()+20,horizon=self.task.horizon)
            self.assertEqual(stats["factors"]["level"]["valid_days"],len(rows))
            ridge = ridge_signals(self.panel,self.entries,self.task.train,bounds,horizon=5)
            self.assertEqual(list(ridge.index),list(opens.index[:-6]))

    @unittest.skipUnless(os.getenv("QUANT_BENCH_DOCKER_TESTS")=="1", "requires Docker")
    def test_real_prediction_and_end_to_end(self):
        image = os.getenv("QUANT_BENCH_IMAGE_V2","quant-bench-research:2")
        model = self.root/"model"
        model.mkdir(mode=0o755)
        (model/"predict.py").write_text(
            "def predict(history, as_of, symbols):\n"
            "    assert 'y' not in history and history.date.max() == as_of\n"
            "    return {s: i/1000 for i,s in enumerate(sorted(symbols))}\n")
        for stage in ("validation", "test"):
            truth = open_to_open_returns(self.panel, getattr(self.task,stage), horizon=5)
            for kind in ("prediction","end_to_end"):
                task = sample(kind).model_copy(update={"horizon":5, "difficulty":"hard" if kind=="end_to_end" else None})
                session = Session(task, None, lambda *a, **k: None)
                set_prices(session, self.panel.assign(in_universe=True))
                if kind == "prediction":
                    from quant_bench.evaluation.prediction import score_bundle
                    metrics = score_bundle(task, session, model, image, stage, 90)
                else:
                    metrics = score_submission(task,session,self.root,image,stage,component="prediction")["model"]
                self.assertEqual(metrics["pairs"], int(truth.notna().sum().sum()))
                pred = pd.Series({s:i/1000 for i,s in enumerate(sorted(truth.columns))})
                self.assertAlmostEqual(metrics["mse"], float(((truth-pred)**2).stack().mean()))
