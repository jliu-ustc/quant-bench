"""Parity with pinned Qlib and isolation of mutable daily history snapshots."""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from qlib.contrib.data.loader import Alpha158DL

from quant_bench.contracts import CandidateError, MissingCapability
from quant_bench.data.session import Session
from quant_bench.evaluation.alpha158 import factors
from quant_bench.evaluation.factor import factor_bars, formula, legacy_parser, vwap
from quant_bench.evaluation.mining import validate_expression
from quant_bench.evaluation.prediction import score_bundle
from quant_bench.evaluation.strategy import strategy_process
from quant_bench.research.history import MarketHistory
from test_v3 import fixture, sample, set_prices


class ExtendedAlphaTests(unittest.TestCase):
    def test_all_alpha158_expressions_match_qlib_with_truncation(self):
        rng = np.random.default_rng(53)
        dates = pd.bdate_range("2024-01-02", periods=84)
        idx = pd.MultiIndex.from_product([["a", "b"], dates], names=["symbol", "date"])
        prices = rng.uniform(12, 13, len(idx))
        panel = pd.DataFrame(dict(open=prices, close=prices+rng.uniform(-.1,.1,len(idx)),
                                  high=prices+.3, low=prices-.3,
                                  volume=rng.integers(200,500,len(idx))), index=idx)
        panel.loc[("a", dates[15]), :] = np.nan
        panel.loc[("b", dates[23]), "volume"] = 0
        panel["hfq_factor"] = np.where(np.arange(len(idx)) % 2, 1.5, 1.)
        panel["amount"] = panel.open * panel.volume / panel.hfq_factor
        sources, names = Alpha158DL.get_feature_config()
        items = dict(zip(names, sources, strict=True))
        self.assertEqual(len(items),158)
        expected = factors(panel)
        cut = panel.loc[panel.index.get_level_values("date") < dates[63]]
        for name, source in items.items():
            with self.subTest(name=name):
                validate_expression(source)
                actual = formula(source, panel)
                np.testing.assert_allclose(actual, expected[name].unstack("symbol"), rtol=1e-6, equal_nan=True)
                pd.testing.assert_frame_equal(formula(source, cut), actual.iloc[:63], check_exact=True)

    def test_vwap_supplement_and_training_parity(self):
        idx = pd.MultiIndex.from_product([["A"], pd.date_range("2025-01-01", periods=4)],
                                         names=["symbol", "date"])
        bars = pd.DataFrame(dict(open=20., high=22., low=18., close=21., volume=[10, 20, 0, 10],
                                 amount=[100., np.nan, np.nan, np.nan], hfq_factor=2.,
                                 raw_vwap=[10., 10.25, 99., np.nan]), index=idx)
        train = factor_bars(bars)
        np.testing.assert_allclose(train.vwap, [20., 20.5, np.nan, np.nan], equal_nan=True)
        self.assertNotIn("raw_vwap", train)
        self.assertNotIn("hfq_factor", train)
        for source in ("$vwap/$close", "Mean($vwap, 2)"):
            pd.testing.assert_frame_equal(formula(source, train), formula(source, bars), check_exact=True)
        with self.assertRaises(MissingCapability):
            vwap(bars)
        self.assertTrue(factor_bars(bars.drop(columns=["amount", "raw_vwap"])).vwap.isna().all())
        token = legacy_parser.set("pre_vwap")
        try:
            with self.assertRaises(CandidateError):
                formula("$vwap", bars)
            old = formula("Slope($close, 2)", bars)
        finally:
            legacy_parser.reset(token)
        pd.testing.assert_frame_equal(old, formula("Slope($close, 2)", bars))

    def test_restricted_grammar(self):
        for source in ("Quantile($close,0,0.2)", "Slope($close,-1)", "IdxMax($close,253)",
                       "IdxMin($close,2+3)", "Resi($close,True)", "Rsquare($close,1.0)",
                       "Quantile($close,5,2)", "Quantile($close,5,-.1)", "Quantile($close,5,True)",
                       "Quantile($close,5,1/2)", "Quantile($close,5,$volume)",
                       "Greater(1,2)", "$close>1>0", "$open == $close", "Less($close,Ref($open,-1))",
                       "Slope($close.shift(-1),5)", "Ref($vwap,-1)", "$raw_vwap", "$amount", "eval('1')"):
            with self.subTest(source=source), self.assertRaises(CandidateError):
                validate_expression(source)
        for source in ("Quantile($close,252,1)", "Quantile($low,1,0)", "Less(0, $open)", "0<$close"):
            validate_expression(source)
        token = legacy_parser.set(True)
        try:
            with self.assertRaises(CandidateError):
                formula("Slope($close, 5)", None)
        finally:
            legacy_parser.reset(token)


class HistoryTests(unittest.TestCase):
    def test_incremental_equivalence_and_mutation_isolation(self):
        cache, rows = MarketHistory(), []
        def row(key, price, volume, signal):
            return {"symbol":key,"date":"2025-04-01","close":price,"volume":volume,"f":signal}
        batches = [[row("A",10.,100,None),row("C",12.,300,None)], [],
                   [row("B",11.,None,1.)], [row("B",None,400,None)], [], [row("C",9.,500,.9)]]
        real = pd.DataFrame.from_records
        with patch.object(pd.DataFrame,"from_records",wraps=real) as build:
            for block in batches:
                rows.extend(block)
                view = cache.advance(block)
                pd.testing.assert_frame_equal(view,real(rows))
                view.iloc[0,0] = "tampered"
                view.loc[0,"close"] = -999
                view["extra"] = 123
                view.index = range(1, len(view)+1)
            self.assertEqual([len(c.args[0]) for c in build.call_args_list],[2,1,1,1])
        pd.testing.assert_frame_equal(cache.advance([]),real(rows))

    @unittest.skipUnless(os.getenv("QUANT_BENCH_DOCKER_TESTS")=="1", "requires Docker")
    def test_mutating_model_strategy_and_fraction_across_days(self):
        task = sample("end_to_end")
        panel = fixture(task)
        session = Session(task,None,lambda *a,**kw:None)
        set_prices(session,panel)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))/"bundle"
        folder.mkdir(mode=0o755)
        image = os.getenv("QUANT_BENCH_IMAGE_V2", "quant-bench-research:2")
        check = """
def mutate(history, as_of):
    assert history.date.max() == as_of and history.close.min() > 0
    assert 'added' not in history and 'y' not in history
    assert history.index.tolist() == list(range(len(history)))
    history.loc[:, "close"] = -1
    history["added"] = True
    history.drop(index=0, inplace=True)
"""
        (folder/"predict.py").write_text(check+"""
def predict(history, as_of, symbols):
    mutate(history, as_of)
    return {s:float(i) for i,s in enumerate(symbols)}
""")
        m = score_bundle(task,session,folder,image,"test",90)
        self.assertGreater(m["valid_days"],1)
        (folder/"strategy.py").write_text(check+"""
def compute_weights(day,history,*args):
    mutate(history,day)
    return {}
def rebalance_fraction(day,history,*args):
    mutate(history,day)
    return .5
""")
        dates = panel.index.unique("date")[-4:]
        for fraction in (True,False):
            with strategy_process(image,folder,panel,time.monotonic()+60,15,fraction_only=fraction) as f:
                for day in (dates[0],dates[0],dates[1],dates[3]):
                    self.assertEqual(f(day,{}, {},None), .5 if fraction else {})
