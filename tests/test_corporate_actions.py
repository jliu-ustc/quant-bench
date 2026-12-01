import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import pandas as pd

from quant_bench.contracts import DataConflict, MissingCapability, Task, Trading
from quant_bench.data.corporate_actions import Distribution, distributions, reconcile
from quant_bench.evaluation.alpha158 import vwap
from quant_bench.evaluation.metrics import next_close_returns
from quant_bench.evaluation.portfolio import score
from quant_bench.report import summarize_usage


class PriceTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2024-07-09", periods=4, name="date")
        self.raw = pd.DataFrame({"close": [10.05, 10.05, 10.05, 10.05], "volume": 100,
                                 "amount": 1005.0}, index=self.dates)
        self.ex = self.dates[2]
        self.factors = pd.Series([1., 10.05 / 10.045], index=self.dates[[0, 2]])
        self.hfq = self.raw.copy()
        self.hfq["close"] = (self.raw.close * self.factors.reindex(self.dates, method="ffill")).round(2)
        self.row = {"实施方案公告日期": "2024-07-01", "股权登记日": "2024-07-10", "除权日": "2024-07-11",
                    "报告时间": "2023年报", "分红类型": "年度分红", "派息比例": 0.05}
        self.events = distributions("sh600036", [self.row, self.row])

    def audit(self, events=None):
        return reconcile("sh600036", self.dates[1:], self.raw, self.hfq, self.factors,
                         self.events if events is None else events, True)

    def test_ex_date_reference_and_adjusted_vwap(self):
        hfq, raw = self.audit()
        self.assertEqual(len(raw.loc[self.ex, "distributions"]), 1)
        self.assertEqual(raw.at[self.ex, "reference"], 10.05)
        self.assertNotIn("limit_up", raw)
        self.assertNotIn("limit_down", raw)
        self.assertAlmostEqual(vwap(hfq)[self.ex], 10.05 * self.factors[self.ex])
        self.assertAlmostEqual(next_close_returns(hfq[["close"]]).iloc[0, 0],
                               self.hfq.close[self.ex] / 10.05 - 1)

    def test_partial_provider_limits_are_not_filled(self):
        self.raw["limit_up"] = 12.
        self.raw.loc[self.ex, "limit_up"] = float("nan")
        _, raw = self.audit()
        self.assertEqual(raw.at[self.dates[1], "limit_up"], 12.)
        self.assertTrue(pd.isna(raw.at[self.ex, "limit_up"]))
        self.assertNotIn("limit_down", raw)

    def test_sources_must_agree_in_both_directions(self):
        with self.assertRaisesRegex(DataConflict, "2024-07-11"):
            self.audit({})
        wrong_day = {self.dates[3]: self.events[self.ex]}
        with self.assertRaises(DataConflict):
            self.audit(wrong_day)
        self.hfq.loc[self.ex, "close"] += 0.02
        with self.assertRaisesRegex(DataConflict, "differs from hfq"):
            self.audit()

    def test_dividend_amount_and_duplicate_conflict(self):
        with self.assertRaisesRegex(DataConflict, "conflicting dividend"):
            distributions("sh600036", [self.row, {**self.row, "派息比例": 1}])
        events = distributions("sh600036", [{**self.row, "派息比例": 2}])
        with self.assertRaisesRegex(DataConflict, "distribution reference"):
            self.audit(events)

    def test_provider_limits_and_exemption_survive(self):
        self.raw["limit_up"], self.raw["limit_down"] = 12., 8.
        self.raw["no_price_limit"] = True
        _, raw = self.audit()
        self.assertEqual(tuple(raw.loc[self.ex, ["limit_up", "limit_down", "no_price_limit"]]), (12., 8., True))


class PortfolioDividendTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2024-07-01", periods=10, name="date")
        self.record, self.ex = self.dates[-4:-2]
        prices = pd.DataFrame({"close": 10., "open": 10., "volume": 1000,
                               "reference": 10., "distributions": [()] * len(self.dates)}, index=self.dates)
        self.panel = pd.concat({"sh600036": prices.copy(), "sh600000": prices.copy()}, names=["symbol", "date"])
        self.panel.loc[("sh600036", slice(self.ex, None)), ["open", "close", "reference"]] = 9.
        self.event = Distribution(self.record, Decimal("1"), Decimal(0))
        self.panel.at[("sh600036", self.ex), "distributions"] = (self.event,)
        self.signals = pd.DataFrame(20., columns=["sh600036", "sh600000"], index=self.dates)
        self.rules = Trading(initial_cash=1000, max_weight=1, max_turnover=2, buy_fee=0, sell_fee=0)
        self.period = (self.dates[-5], self.dates[-1])

    def test_rebalance_sizes_with_dividend_and_uses_hfq_history(self):
        source = f"""def weights(s):
 if s['date'] < '{self.record.date()}': return {{'sh600036': 1}}
 if s['date'] == '{self.record.date()}': return {{'sh600036': .45, 'sh600000': .3}}
 assert abs(s['cash'] - 250) < 1e-8
 assert abs(s['weights']['sh600036'] - .45) < 1e-8
 assert abs(s['weights']['sh600000'] - .3) < 1e-8
 assert s['history']['sh600036'][-1] == 0 and s['predictions']['sh600036'] == 0
 return {{'sh600036': .45, 'sh600000': .3}}
"""
        result = score(source, self.panel, self.period, self.rules, signal_close=self.signals)
        self.assertAlmostEqual(result["arr"], 0)
        self.assertAlmostEqual(result["mean_turnover"], (1 + .45 + .30) / 4)

    def test_record_date_entitlement_survives_sale_before_ex_date(self):
        earlier = self.dates[-5]
        self.panel.at[("sh600036", self.ex), "distributions"] = (Distribution(earlier, Decimal("1"), Decimal(0)),)
        source = f"""def weights(s):
 if s['date'] < '{earlier.date()}': return {{'sh600036': 1}}
 if s['date'] == '{self.ex.date()}': assert abs(s['cash'] - 1100) < 1e-8
 return {{}}
"""
        score(source, self.panel, (self.dates[-6], self.dates[-1]), self.rules, signal_close=self.signals)

    def test_stock_distributions_report_specific_capability(self):
        event = Distribution(self.record, Decimal(0), Decimal(".1"))
        self.panel.at[("sh600036", self.ex), "distributions"] = (event,)
        with self.assertRaisesRegex(MissingCapability, "sh600036 .*unsupported stock distribution"):
            score("def weights(s): return {'sh600036': 1}", self.panel, self.period, self.rules)


class ScoreVersionTests(unittest.TestCase):
    def test_provider_limit_portfolio_versions(self):
        task = Task.load(Path(__file__).resolve().parents[1] / "tasks/portfolio/cn_001.yaml")
        self.assertEqual(task.evaluator_version, "portfolio-limits-1-hfq")
        self.assertEqual(task.model_copy(update={"adjustment": "none"}).evaluator_version, "portfolio-limits-1-raw")

    def test_factor_summary_excludes_diagnostics_and_keeps_legacy(self):
        version = "factor-coverage-1-hfq"
        runs = [(version, {"eligibility": "eligible", "rank_ic": .2, "valid_days": 10}),
                (version, {"eligibility": "ineligible", "rank_ic": None, "pairs": 2,
                           "diagnostics": {"rank_ic": 1}}),
                (version, {"eligibility": "not_evaluable", "rank_ic": None}),
                ("alphabench-2", {"rank_ic": 1, "pairs": 2})]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (evaluator, metrics) in enumerate(runs):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                (folder / "result.json").write_text(json.dumps({"status": "scored", "task_id": "factor",
                    "evaluator": evaluator, "metrics": metrics, "usage_source": "caller", "usage": 1}))
            report = summarize_usage(Path(tmp), include_scores=True)
        groups = report["scores_by_task_and_evaluator"]["factor"]
        self.assertEqual(groups[version]["runs"], 3)
        self.assertEqual(groups[version]["eligibility"], {"eligible": 1, "ineligible": 1, "not_evaluable": 1})
        self.assertEqual(groups[version]["metrics"], {"rank_ic": {"runs": 1, "mean": .2}})
        self.assertEqual(groups["alphabench-2"]["metrics"]["rank_ic"]["mean"], 1)
        self.assertEqual(report["usage_by_source"]["caller"]["total_tokens"], 4)

    def test_separate_scores_and_ignore_missing_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, (version, metric) in enumerate([("v1", 10), ("v2", 2), ("v2", None), (None, 12)]):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                (folder / "result.json").write_text(json.dumps({"status": "scored", "task_id": "test",
                    "evaluator": version, "metrics": {"mse": metric}}))
            report = summarize_usage(Path(tmp), include_scores=True)
            groups = report["scores_by_task_and_evaluator"]["test"]
            self.assertEqual(groups["v1"]["metrics"]["mse"]["mean"], 10)
            self.assertEqual(groups["v2"], {"runs": 2, "metrics": {"mse": {"runs": 1, "mean": 2}}})
            self.assertEqual(report["scored_runs_without_version_or_task"], 1)
