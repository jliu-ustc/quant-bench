import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from qlib.contrib.data.handler import Alpha158
from qlib.data import ops
from qlib.data.base import Feature
from qlib.utils import parse_field

from quant_bench.contracts import CandidateError, MissingCapability, Task
from quant_bench.evaluation.factor.expressions import factors, vwap
from quant_bench.evaluation.prediction import batches
from quant_bench.runner import Run
from test_benchmark import ROOT, TestSkill


class Alpha158Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates = pd.bdate_range("2023-01-02", periods=70, name="date")
        rng = np.random.default_rng(12)
        close = rng.uniform(10, 20, len(dates))
        volume = rng.integers(2000, 5000, len(dates))
        frame = pd.DataFrame(dict(open=close-.2, high=close+.3, low=close-.4,
                                  close=close, volume=volume, amount=(close+.1)*volume), index=dates)
        cls.panel = pd.concat({"sh600000": frame}, names=["symbol", "date"])

    def test_standard_qlib_values_order_and_vwap(self):
        bars = self.panel.loc["sh600000"].copy()
        bars["vwap"] = bars.amount / bars.volume
        exprs, names = Alpha158.get_feature_config(None)
        def field(expr, symbol, start, end, freq):
            return bars[expr._name].iloc[start:end+1].astype("float32").copy()
        with patch("qlib.data.cache.H", {"f": {}}), patch.object(Feature, "_load_internal", field):
            expected = {name: eval(parse_field(source), {"Operators": ops}).load(
                "sh600000", 0, len(bars)-1, "day") for name, source in zip(names, exprs)}
        actual = factors(self.panel).loc["sh600000"]
        self.assertEqual(actual.columns.tolist(), names)
        self.assertEqual(len(names), 158)
        np.testing.assert_allclose(actual, pd.DataFrame(expected), equal_nan=True, rtol=1e-6)
        np.testing.assert_allclose(actual.VWAP0, bars.vwap / bars.close, rtol=1e-6)

    def test_visibility_and_future_independence(self):
        dates = self.panel.index.unique("date")
        first = self.panel.loc[self.panel.index.get_level_values("date") <= dates[64]]
        full = factors(self.panel)
        pd.testing.assert_frame_equal(factors(first), full.loc[first.index])
        _, request, _ = next(batches(self.panel, (dates[64], dates[-1]), full))
        self.assertTrue(all(r["date"] <= request["as_of"] for r in request["rows"]))
        self.assertEqual(set(request["rows"][0]), {"date", "symbol", *full.columns})
        json.dumps(request, allow_nan=False)

    def test_vwap_only_requires_traded_member_days(self):
        bars = pd.DataFrame({
            "volume": [10, 10, 0, 10],
            "in_universe": [False, False, True, True],
            "hfq_factor": 2.,
        })
        for field, data in (("raw_vwap", [5., np.nan, np.nan, 6.]),
                            ("amount", [50., np.nan, np.nan, 60.])):
            with self.subTest(field=field):
                panel = bars.assign(**{field: data})
                np.testing.assert_allclose(vwap(panel), [10., np.nan, np.nan, 12.], equal_nan=True)
                panel.loc[1, "in_universe"] = True
                with self.assertRaises(MissingCapability):
                    vwap(panel)

    def test_missing_amount(self):
        with self.assertRaises(MissingCapability):
            vwap(self.panel.drop(columns="amount"))
        bad = self.panel.copy()
        bad.iloc[0, bad.columns.get_loc("amount")] = np.nan
        with self.assertRaises(MissingCapability):
            vwap(bad)

    def test_market_tools_use_training_partition_only(self):
        task = Task.load(ROOT / "tests/tasks/prediction/alpha158_cn_001.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            run = Run(task, TestSkill(), tmp)
            self.addCleanup(run.close)
            query = dict(symbol=task.universe[0], start=str(task.train[0]),
                         end=str(task.train[1]), columns=["close", "volume"])
            result = run.dispatch("get_market_bars", query, "query")
            self.assertGreater(result["total_rows"], len(result["rows"]))
            self.assertEqual(result["price_mode"], task.research_price)
            handle = {"result_id": result["result_id"]}
            count = run.dispatch("aggregate_result", dict(handle, column="close", operation="count"), "count")
            self.assertEqual(count["value"], result["total_rows"])
            last = run.dispatch("compute_result", dict(handle, source="def compute(rows): return rows[-1]['date']"),
                                "compute")
            self.assertLessEqual(last["value"], query["end"])
            self.assertEqual(run.trials, [])

            # A loaded private partition must never widen the query window.
            run.session.history("test")
            for period in (task.validation, task.test):
                with self.subTest(period=period), self.assertRaises(CandidateError):
                    run.dispatch("get_market_bars", dict(query, end=str(period[0])), str(period[0]))
            with self.assertRaises(CandidateError):
                run.dispatch("get_market_bars", dict(query, symbol="sz300001"), "outside-universe")

    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires research image")
    def test_table_and_frozen_score(self):
        class Skill(TestSkill):
            def fetch(self, name, args):
                rows = super().fetch(name, args)
                for row in rows:
                    if "close" in row:
                        row["amount"] = row["volume"] * row["close"]
                return rows

        task = Task.load(ROOT / "tests/tasks/prediction/alpha158_cn_001.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            run = Run(task, Skill(), tmp)
            try:
                entry = """def predict(history, as_of, symbols):
    assert len(history.columns) == 160 and 'y' not in history and 'close' not in history
    assert history.date.max() == as_of
    return dict.fromkeys(symbols, 0.0)
"""
                source = """from pathlib import Path
import pandas as pd
root = Path('/data/train')
assert [p.name for p in root.iterdir()] == ['alpha158.csv']
f = pd.read_csv(root / 'alpha158.csv')
assert len(f.columns) == 161 and f.date.max() < '2024' and f.y.notna().any()
assert f[f.date.isin(sorted(f.date.unique())[-2:])].y.isna().all()
Path('model').mkdir()
""" + f"Path('model/predict.py').write_text({entry!r})"
                experiment = run.dispatch("run_python", {"source":source}, "train")
                self.assertEqual(experiment["exit_code"], 0, experiment)
                trial = run.dispatch("trial", {"bundle_dir":"model"}, "validate")
                self.assertEqual(trial["status"], "ok", trial)
                self.assertEqual(trial["primary_metric"], "rank_ic")
                self.assertIsNone(trial["metrics"]["rank_ic"])
                self.assertIn("no primary score", trial["feedback"])
                run.dispatch("submit_final", {"candidate":1}, "freeze")
                from quant_bench.evaluation.prediction import score_bundle
                with patch("quant_bench.runner.score_bundle", wraps=score_bundle) as scorer:
                    result = run.finish("completed")
                    self.assertEqual(run.finish("completed"), result)
                    scorer.assert_not_called()
                self.assertEqual(result["status"], "submitted", result)
                metrics = score_bundle(run.task, run.session, run.report.path / "submission", run.research.image, "test", 90)
                self.assertEqual(result["evaluator"], "prediction-rankic-2-hfq")
                self.assertIsNone(metrics["rank_ic"])
                self.assertEqual(metrics["valid_days"], 0)
                opens = run.session.partition("test").open.unstack("symbol")
                errors_bps = ((opens.shift(-2) / opens.shift(-1) - 1) * 10_000).stack()
                mse_bps2 = errors_bps.pow(2).mean()
                self.assertAlmostEqual(metrics["mse"], mse_bps2 / 100_000_000)
                self.assertAlmostEqual(metrics["mse_bps2"], mse_bps2)
                self.assertAlmostEqual(metrics["rmse_bps"], mse_bps2**0.5)
            finally:
                run.close()
