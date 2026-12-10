import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_bench.authoring import calibrate_risk
from quant_bench.contracts import Task
from quant_bench.evaluation.portfolio.backtest import match_open, share_caps
from quant_bench.evaluation.portfolio.backtest import score
from quant_bench.walk_forward import aggregate


class AllocationExecutionTests(unittest.TestCase):
    def setUp(self):
        self.task = Task.load("Legacy/tasks/portfolio/portfolio_us_1d_easy/task.yaml")
        self.rules = self.task.portfolio
        self.dates = pd.bdate_range("2025-01-01", periods=28)
        index = pd.MultiIndex.from_product([["A"], self.dates], names=["symbol", "date"])
        self.panel = pd.DataFrame(dict(open=100., close=100., raw_open=10., volume=419.,
                                       in_universe=True, suspended=False), index=index)

    def test_calibration_uses_quarter_history_and_task_cadence(self):
        dates = pd.bdate_range("2024-12-02", "2025-06-30")
        index = pd.MultiIndex.from_product([["A"], dates], names=["symbol", "date"])
        panel = self.panel.iloc[:0].reindex(index).assign(
            open=100., close=100., raw_open=10., volume=400., in_universe=True, suspended=False)
        periods = pd.period_range("2025Q1", "2025Q2", freq="Q")
        history = calibrate_risk.RiskHistory(panel)
        for _, bars, bounds in calibrate_risk.quarter_panels(panel, periods, self.rules.volume_lookback):
            sessions = dates[(dates >= str(bounds[0])) & (dates <= str(bounds[1]))]
            self.assertEqual(len(bars) - len(sessions), 20)
            self.assertEqual(bars.index.get_level_values("date").max(), sessions[-1])
            bars = bars.copy()
            bars.loc[("A", sessions[0]), "volume"] = 8400.
            cap = share_caps(bars, sessions[:2], ["A"], self.rules)
            self.assertEqual(cap[1, 0], 20)  # (19 * 400 + 8400) / 20 * 2.5%

            for cadence in (1, 5):
                task = self.task.model_copy(update={"rebalance_sessions": cadence})
                calls = []

                def allocate(method, day, history, state, constraints, signals):
                    calls.append((day, state["cash"], state["weights"]["A"]))
                    return {"A": .05}

                with patch.object(calibrate_risk, "allocate", side_effect=allocate):
                    _, observed = calibrate_risk.native(task, history, bars, bounds, None, "equal", None)
                self.assertEqual([row[0] for row in calls], list(sessions[:-2:cadence]))
                self.assertEqual(calls[0][1:], (self.rules.initial_cash, 0.))
                self.assertEqual([row[0] for row in observed], list(sessions[1:]))

    def test_capacity_excludes_execution_day_and_old_volume(self):
        dates, panel = self.dates, self.panel
        panel.loc[("A", dates[0]), "volume"] = 1000000.
        panel.loc[("A", dates[20]), "volume"] = 19.
        panel.loc[("A", dates[21]), "volume"] = 1e9
        cap = share_caps(panel, dates, ["A"], self.rules)[:, 0]
        self.assertEqual(cap[0], 0)
        self.assertEqual(cap[1], 25000)
        self.assertEqual(cap[21], np.floor((419 * 19 + 19) / 20 * .025))
        self.assertGreater(cap[22], cap[21])
        panel["volume"] = np.nan
        panel.loc[("A", dates[18]), "volume"] = 800.
        panel.loc[("A", dates[19]), "suspended"] = True
        cap = share_caps(panel, dates, ["A"], self.rules)[:, 0]
        self.assertEqual(cap[18], 0)
        self.assertEqual(cap[19], 20)
        self.assertEqual(cap[20], 10)

    def test_price_bounds_capacity_then_cash_and_fees(self):
        r = self.rules
        price = np.full(3, 10.)
        fills = match_open(0., np.array([1000., 1000., 0.]), np.array([0., 0., 1000.]),
                           price, np.array([20., 5., 10.]), np.array([10.002, np.inf, np.inf]),
                           np.array([0., 0., 9.998]), r)
        np.testing.assert_allclose(fills.fill_price, [10.002, 10.005, 9.998])
        self.assertTrue(fills.limited.all())
        self.assertAlmostEqual(fills.cash, 0.)
        self.assertAlmostEqual(fills.sell_value.sum(), 99.98)
        self.assertAlmostEqual(fills.buy_value.sum() * (1+r.buy_fee), 99.98 * (1-r.sell_fee))
        self.assertAlmostEqual(fills.position_change[0] / fills.position_change[1], 4.)
        shares = (fills.buy_value + fills.sell_value) / fills.fill_price
        self.assertTrue(np.all(shares <= np.array([20., 5., 10.]) + 1e-9))
        self.assertAlmostEqual(fills.slippage.sum(), np.dot(shares, abs(fills.fill_price-price)))

    def test_partial_fills_forced_exit_and_expired_targets(self):
        dates, panel = self.dates, self.panel
        panel.loc[("A", slice(dates[23], None)), "in_universe"] = False
        panel.loc[("A", dates[23]), "suspended"] = True
        def decide(day, state, limits, signal):
            return {"A": .05} if day in dates[20:23] else {}
        with tempfile.TemporaryDirectory() as tmp:
            result = score(decide, panel, (dates[20], dates[-1]), self.rules,  output=Path(tmp))
            trades = pd.read_parquet(Path(tmp)/"trades.parquet").set_index("execution_date")
            self.assertEqual(result["volume_limited_orders"], trades.volume_limited.eq(True).sum())
            self.assertGreaterEqual(result["volume_limited_orders"], 3)
            self.assertAlmostEqual(result["slippage_cost"], trades.slippage_cost.sum())
            self.assertEqual(trades.loc[dates[23], "sell"], 0.)
            self.assertGreater(trades.loc[dates[24], "sell"], 0.)
            self.assertGreater(trades.loc[dates[25], "sell"], 0.)
            buys = trades[trades.buy > 0]
            np.testing.assert_allclose(buys.buy / buys.raw_fill_price, 10.)
            self.assertTrue((buys.raw_open == 10.).all())
            self.assertAlmostEqual(result["fees"], trades.buy.sum()*self.rules.buy_fee + trades.sell.sum()*self.rules.sell_fee)
            nav = pd.read_parquet(Path(tmp)/"nav.parquet").nav
            self.assertAlmostEqual(nav.iloc[-1], self.rules.initial_cash-result["fees"]-result["slippage_cost"])
        with tempfile.TemporaryDirectory() as tmp:
            def once(day, *args):
                return {"A": .05} if day == dates[20] else {}
            score(once, self.panel, (dates[20], dates[-1]), self.rules,  output=Path(tmp))
            t = pd.read_parquet(Path(tmp)/"trades.parquet")
            self.assertEqual(t.buy.gt(0).sum(), 1)
            self.assertEqual(t.sell.gt(0).sum(), 1)

    def test_cash_and_versioned_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = score(lambda *args: {}, self.panel, (self.dates[20], self.dates[-1]), self.rules,
                            output=Path(tmp))
            self.assertEqual(result["slippage_cost"], 0.)
            self.assertEqual(result["volume_limited_orders"], 0)
        config = self.task.model_dump()
        config["portfolio"].pop("slippage_bps")
        with self.assertRaises(ValueError):
            Task.model_validate(config)
        config = self.task.model_dump()
        config["allocation_rules"]["rule"] = "allocation-utility-v1"
        with self.assertRaises(ValueError):
            Task.model_validate(config)
        self.assertNotIn("slippage_bps", self.task.with_v1_allocation_execution().portfolio.model_dump())

    def test_aggregation_rejects_mixed_execution_rules(self):
        rows = [dict(task_id=f"portfolio_cn_1d_easy_wf{i}", status="scored", primary_metric="portfolio_utility",
                     rules_sha256="v2", snapshot_sha256="data", metrics=dict(portfolio_utility=.1))
                for i in (1, 2, 3)]
        self.assertAlmostEqual(aggregate(rows)[0]["score"], .1)
        rows[1]["rules_sha256"] = "v1"
        self.assertIsNone(aggregate(rows)[0]["score"])
