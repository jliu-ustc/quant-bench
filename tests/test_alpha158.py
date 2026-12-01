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
from quant_bench.evaluation.alpha158 import factors, vwap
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

    def test_missing_amount_and_no_raw_tools(self):
        with self.assertRaises(MissingCapability):
            vwap(self.panel.drop(columns="amount"))
        bad = self.panel.copy()
        bad.iloc[0, bad.columns.get_loc("amount")] = np.nan
        with self.assertRaises(MissingCapability):
            vwap(bad)
        task = Task.load(ROOT / "tasks/prediction/alpha158_cn_001.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            run = Run(task, TestSkill(), tmp)
            for name in ("get_data", "search_interfaces", "describe_interface", "compute_result", "aggregate_result"):
                with self.assertRaises(CandidateError):
                    run.dispatch(name, {}, name)
            self.assertEqual(run.session.partitions, {})


    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires research image")
    def test_table_and_frozen_score(self):
        class Skill(TestSkill):
            def fetch(self, name, args):
                rows = super().fetch(name, args)
                for row in rows:
                    if "close" in row:
                        row["amount"] = row["volume"] * row["close"]
                return rows

        task = Task.load(ROOT / "tasks/prediction/alpha158_cn_001.yaml")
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
assert f[f.date == f.date.max()].y.isna().all()
Path('model').mkdir()
""" + f"Path('model/predict.py').write_text({entry!r})"
                experiment = run.dispatch("run_python", {"source":source}, "train")
                self.assertEqual(experiment["exit_code"], 0, experiment)
                trial = run.dispatch("trial", {"bundle_dir":"model"}, "validate")
                self.assertEqual(trial["status"], "ok", trial)
                run.dispatch("submit_final", {"candidate":1}, "freeze")
                from quant_bench.evaluation.prediction import score_bundle
                with patch("quant_bench.runner.score_bundle", wraps=score_bundle) as scorer:
                    result = run.finish("completed")
                    self.assertEqual(run.finish("completed"), result)
                    scorer.assert_called_once()
                self.assertEqual(result["status"], "scored", result)
                self.assertEqual(result["primary_metric"], "mse")
                closes = run.session.partition("test").close.unstack("symbol")
                self.assertAlmostEqual(result["metrics"]["mse"], ((closes.shift(-1)/closes - 1)**2).stack().mean())
            finally:
                run.close()
