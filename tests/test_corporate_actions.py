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


class AdjustedPortfolioTests(unittest.TestCase):
    def test_quartz_ex_date_and_directional_limit(self):
        days = pd.bdate_range("2024-05-20", periods=3, name="date")
        bars = pd.DataFrame({"open": [114.13, 115.01, 116.04], "close": [115.01, 116.42, 116.28],
                             "raw_open": [69.98, 70.52, 43.67], "limit_up": [76.52, 77.57, 48.19],
                             "limit_down": [62.60, 63.47, 39.43], "volume": 100}, index=days)
        panel = pd.concat({"sh603688": bars}, names=["symbol", "date"])
        rules = Trading(initial_cash=100, max_weight=1, max_turnover=2, buy_fee=0, sell_fee=0,
                        price_limits="directional")
        result = score("def weights(s): return {'sh603688': 1}", panel, (days[0], days[-1]), rules)
        self.assertAlmostEqual(result["arr"], (116.28 / 115.01) ** 126 - 1)
        self.assertAlmostEqual(result["mdd"], 1 - 116.28 / 116.42)
        self.assertAlmostEqual(result["mean_turnover"], .5)
        # Buying only on the ex-date earns only the intraday return.
        late = "def weights(s): return {'sh603688': 1} if s['date']=='2024-05-21' else {}"
        result = score(late, panel, (days[0], days[-1]), rules)
        self.assertAlmostEqual(result["arr"], (116.28 / 116.04) ** 126 - 1)
        panel.loc[("sh603688", days[-1]), "limit_up"] = 43.67
        self.assertEqual(score(late, panel, (days[0], days[-1]), rules)["mean_turnover"], 0)


class ScoreVersionTests(unittest.TestCase):
    def test_provider_limit_portfolio_versions(self):
        task = Task.load(Path(__file__).resolve().parents[1] / "tests/tasks/portfolio/cn_001.yaml")
        self.assertEqual(task.evaluator_version, "portfolio-weights-1-hfq")
        self.assertEqual(task.adjustment.execution, "hfq")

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
