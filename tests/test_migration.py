import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from qlib.data import D

from quant_bench.contracts import Trading
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.metrics import factor_metrics, summarize_ic_rankic
from quant_bench.evaluation.portfolio.backtest import score
from quant_bench.report import encoded, summarize_usage


class MigrationTests(unittest.TestCase):
    def test_factor_warmup_and_panel_isolation(self):
        days = pd.date_range("2024-01-01", periods=4)
        bars = pd.DataFrame({"close": [4., 2., 2., np.nan]}, index=days)
        panel = pd.concat([bars], keys=["sh600000"], names=["symbol", "date"])
        with patch.object(D, "features", create=True, side_effect=AssertionError("external provider")):
            for scale in [1., 2.]:
                scores = formula("Mean($close, 3) + Ref($close, 1)", panel * scale)
                np.testing.assert_allclose(scores.iloc[:, 0], np.array([np.nan, 7., 14/3, 4.]) * scale)

    def test_ir_near_zero_and_resolved_variation(self):
        near_constant = pd.Series([-.5 - 1e-12, -.5 + 1e-12])
        varying = pd.Series([.5 - 1e-8, .5 + 1e-8])
        result = summarize_ic_rankic(near_constant, varying)
        self.assertLess(result["ic_daily_std"], 1e-10)
        self.assertEqual(result["icir"], 0)
        self.assertEqual(result["rank_icir"], varying.mean() / varying.std(ddof=1))
        one_day = summarize_ic_rankic(varying[:1], near_constant[:1])
        self.assertIsNone(one_day["ic_daily_std"])
        self.assertIsNone(one_day["rank_ic_daily_std"])
        self.assertEqual((one_day["icir"], one_day["rank_icir"]), (0, 0))

    def test_ffo_summary(self):
        labels = pd.DataFrame([[1, 2, 3, 4, 5]] * 4, dtype=float)
        scores = labels.copy()
        scores.iloc[-1] = scores.iloc[-1, ::-1].values
        result = factor_metrics(scores, labels)
        self.assertAlmostEqual(result["ic"], .5)
        self.assertAlmostEqual(result["rank_icir"], .5)
        self.assertAlmostEqual(result["factor_rank_turnover"], 2/3)
        self.assertEqual(result["valid_days"], 4)
        self.assertEqual(factor_metrics(labels, labels)["rank_icir"], 0)
        tied = factor_metrics(scores * 0, labels)
        self.assertEqual((tied["pairs"], tied["eligible_pairs"]), (20, 20))
        self.assertEqual((tied["valid_days"], tied["eligible_days"]), (0, 4))
        self.assertEqual(tied["eligibility"], "ineligible")
        self.assertEqual(tied["reasons"], ["insufficient_valid_days"])
        for key in ("ic", "rank_ic", "icir", "rank_icir"):
            self.assertIsNone(tied[key])

    def test_factor_turnover_counts_only_comparable_adjacent_sessions(self):
        labels = pd.DataFrame([[1, 1, 2, 3, 4, 5]] * 4, dtype=float,
                              index=pd.to_datetime(["2024-01-05", "2024-01-08",
                                                    "2024-01-09", "2024-01-10"]))
        for change, expected in ((1, 0.0), (-1, 2.0)):
            scores = labels.iloc[:2].copy()
            scores.iloc[1] *= change
            scores.iloc[1, -1] = np.inf  # exactly five common finite scores
            result = factor_metrics(scores.iloc[::-1], labels.iloc[::-1])
            self.assertEqual(result["factor_rank_turnover"], expected)
            self.assertEqual(result["factor_rank_turnover_pairs"], 1)

        for scores in (labels.iloc[[0, 2]], labels.iloc[:1], labels * 0,
                       labels.iloc[:2, :4], labels * np.inf):
            result = factor_metrics(scores, labels)
            self.assertIsNone(result["factor_rank_turnover"])
            self.assertEqual(result["factor_rank_turnover_pairs"], 0)

    def test_factor_turnover_summary_separates_versions_and_skips_null(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for i, (version, eligibility, turnover, pairs) in enumerate((
                ("factor-coverage-1-hfq", "eligible", 0.0, None),
                ("factor-coverage-1-hfq", "ineligible", 2.0, None),
                ("factor-coverage-2-hfq", "eligible", None, 0),
                ("factor-coverage-2-hfq", "eligible", 0.0, 1),
                ("factor-coverage-2-hfq", "eligible", 2.0, 1),
                ("factor-coverage-2-hfq", "ineligible", 2.0, 1),
            )):
                run = root / str(i)
                run.mkdir()
                (run / "result.json").write_text(encoded({
                    "status": "scored", "task_id": "factor", "evaluator": version,
                    "metrics": {"eligibility": eligibility, "factor_rank_turnover": turnover,
                                "factor_rank_turnover_pairs": pairs},
                }))
            groups = summarize_usage(root, include_scores=True)["scores_by_task_and_evaluator"]["factor"]
            for version, eligible, runs, mean in (("factor-coverage-1-hfq", 1, 1, 0.0),
                                                  ("factor-coverage-2-hfq", 3, 2, 1.0)):
                group = groups[version]
                self.assertEqual(group["runs"], eligible + 1)
                self.assertEqual(group["eligibility"], {"eligible": eligible, "ineligible": 1,
                                                        "not_evaluable": 0})
                self.assertEqual(group["metrics"], {"factor_rank_turnover": {"runs": runs, "mean": mean}})

    def test_factor_sparse_scores_must_still_span_enough_days(self):
        labels = pd.DataFrame([[1, 2, 3, 4, 5]] * 3, dtype=float)
        scores = labels.copy()
        scores.iloc[1:] *= -1
        self.assertAlmostEqual(factor_metrics(scores, labels)["rank_ic"], -1 / 3)
        sparse = scores.iloc[:1, 1::-1]  # two correct ranks, missing dates and symbols
        result = factor_metrics(sparse, labels)
        self.assertEqual((result["pairs"], result["eligible_pairs"]), (2, 15))
        self.assertEqual((result["valid_days"], result["eligible_days"]), (1, 3))
        self.assertAlmostEqual(result["diagnostics"]["rank_ic"], 1)
        self.assertEqual(result["eligibility"], "ineligible")
        self.assertEqual(result["reasons"], ["insufficient_valid_days"])
        self.assertIsNone(result["rank_ic"])

    def test_factor_day_threshold_and_pair_coverage(self):
        labels = pd.DataFrame([[1, 2, 3]] * 10, dtype=float)
        scores = labels.copy()
        scores.iloc[0] = 0
        result = factor_metrics(scores, labels)
        self.assertEqual((result["valid_days"], result["eligible_days"]), (9, 10))
        self.assertEqual(result["eligibility"], "eligible")
        self.assertAlmostEqual(result["rank_ic"], 1)
        scores.iloc[1] = 0
        result = factor_metrics(scores, labels)
        self.assertEqual(result["eligibility"], "ineligible")
        self.assertEqual(result["valid_days"], 8)
        self.assertIsNone(result["rank_ic"])
        self.assertAlmostEqual(result["diagnostics"]["rank_ic"], 1)
        scores = labels.copy()
        scores.iloc[0, 0] = np.inf
        result = factor_metrics(scores, labels)
        self.assertEqual((result["pairs"], result["eligible_pairs"]), (29, 30))
        self.assertEqual(result["valid_days"], 10)
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["eligibility"], "eligible")
        self.assertAlmostEqual(result["rank_ic"], 1)
        sparse = factor_metrics(scores.iloc[:, 1:], labels)
        self.assertEqual((sparse["pairs"], sparse["eligible_pairs"]), (20, 30))
        self.assertAlmostEqual(sparse["rank_ic"], 1)

    def test_factor_daily_ranks_use_only_paired_stocks(self):
        labels = pd.DataFrame([[3, 2, 1, 4], [1, 1, 3, 4], [1, 2, 3, 4]], dtype=float)
        scores = pd.DataFrame([[1, 2, 3, np.nan], [1, 2, np.nan, np.nan], [4, 4, np.inf, np.nan]])
        result = factor_metrics(scores, labels)
        # Returns tie on the second paired cross-section, factor scores on the third.
        self.assertEqual((result["valid_days"], result["eligible_days"]), (1, 3))
        self.assertAlmostEqual(result["diagnostics"]["rank_ic"], -1)
        self.assertEqual((result["pairs"], result["eligible_pairs"]), (7, 12))
        self.assertIsNone(result["rank_ic"])
        archived = factor_metrics(scores, labels, complete_days_only=True)
        self.assertEqual(archived["valid_days"], 0)

    def test_factor_market_mask_and_partial_ties(self):
        labels = pd.DataFrame([[1, 2, 3], [1, 1, 1], [1, np.inf, np.nan]], dtype=float)
        scores = pd.DataFrame([[2, 2, 3], [0, 0, 0], [0, np.nan, np.nan]])
        result = factor_metrics(scores, labels)
        self.assertEqual((result["pairs"], result["eligible_pairs"]), (7, 7))
        self.assertEqual((result["valid_days"], result["eligible_days"]), (1, 1))
        self.assertEqual(result["eligibility"], "eligible")
        self.assertAlmostEqual(result["rank_ic"], np.sqrt(3) / 2)
        scores.iloc[2, 0] = np.nan
        partial = factor_metrics(scores, labels)
        self.assertEqual((partial["pairs"], partial["eligible_pairs"]), (6, 7))
        self.assertEqual(partial["reasons"], [])
        self.assertAlmostEqual(partial["rank_ic"], result["rank_ic"])
        for truth in (labels.iloc[1:], labels * np.nan):
            result = factor_metrics(scores, truth)
            self.assertEqual(result["eligible_days"], 0)
            self.assertEqual(result["eligibility"], "not_evaluable")
            self.assertEqual(result["reasons"], ["no_eligible_days"])
            self.assertIsNone(result["rank_icir"])

    def test_weighted_buys_share_cash_and_feed_back_actual_positions(self):
        dates = pd.date_range("2024-01-01", periods=3)
        bars = pd.DataFrame({"open": [10., 20., 10.], "close": 10., "volume": 100.,
                             "high": 21., "low": 9.}, index=dates)
        panel = pd.concat([bars, bars], keys=["sh600000", "sz000001"], names=["symbol", "date"])
        rules = Trading(initial_cash=100, max_weight=.8, max_turnover=2, buy_fee=0, sell_fee=0)
        def strategy(day, s, limits, signals):
            if str(day.date()) == '2024-01-01':
               return {'sh600000': .75, 'sz000001': .25}
            assert abs(s['cash']) < 1e-8
            assert abs(s['weights']['sh600000'] - .75) < 1e-8
            return {}
        terminal = panel.xs(dates[-1], level="date").assign(date=dates[-1]+pd.Timedelta(days=1)).set_index("date",append=True)
        metrics = score(strategy, pd.concat([panel,terminal]).sort_index(), (dates[0], dates[-1]+pd.Timedelta(days=1)), rules)
        # Buy 100 at the doubled open, mark at 50, sell for 50 the next day.
        self.assertAlmostEqual(metrics["mean_turnover"], 1)
        self.assertAlmostEqual(metrics["mdd"], .5)
        self.assertAlmostEqual(metrics["arr"], .5**126 - 1)
        self.assertAlmostEqual(metrics["sr"], -np.sqrt(126))
        self.assertAlmostEqual(metrics["cr"], metrics["arr"]/.5)
