import os
import tempfile
import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.data.session import BARS
from quant_bench.data.session import Session
from quant_bench.evaluation import evaluate
from quant_bench.evaluation.metrics import factor_metrics
from quant_bench.runner import Run
from test_benchmark import TestSkill, sample


def gap_task(kind, **options):
    # A multi-week gap before validation and one trading day before the test.
    return sample(kind).model_copy(update={
        "train": (date(2023, 12, 1), date(2023, 12, 29)),
        "validation": (date(2024, 3, 4), date(2024, 3, 6)),
        "test": (date(2024, 3, 8), date(2024, 3, 13)),
        **options,
    })


class Bars(TestSkill):
    def fetch(self, name, args):
        rows = super().fetch(name, args)
        for row in rows:
            if "close" in row:
                row["amount"] = row["close"] * row["volume"]
        return rows


def reference_closes(task, field="close"):
    prices = {}
    for symbol in task.universe:
        rows = Bars().fetch(BARS, {
            "symbol": symbol, "adjust": "", "start_date": task.train[0].strftime("%Y%m%d"),
            "end_date": task.test[1].strftime("%Y%m%d"),
        })
        frame = pd.DataFrame(rows)
        prices[symbol] = pd.Series(frame[field].to_numpy(), index=pd.DatetimeIndex(frame.date))
    return pd.DataFrame(prices)


class ContinuousHistoryTests(unittest.TestCase):
    def test_factor_lags_labels_and_research_cutoff(self):
        for adjustment in (sample("factor").adjustment, "none"):
            task = gap_task("factor", adjustment=adjustment)
            run = Run(task, Bars(), self.enterContext(tempfile.TemporaryDirectory()))
            self.addCleanup(run.close)
            session = run.session
            close = reference_closes(task)
            for stage in ("validation", "test"):
                with self.subTest(stage=stage, adjustment=adjustment):
                    start, end = getattr(task, stage)
                    prices = close.loc[str(start):str(end)]
                    with patch("quant_bench.evaluation.factor_metrics", wraps=factor_metrics) as measure:
                        evaluate(task, session, "Ref($close, 1)", stage)
                    scores, labels = measure.call_args.args
                    np.testing.assert_array_equal(scores.columns, prices.columns.sort_values())
                    expected = close[scores.columns].shift().loc[str(start):str(end)].iloc[:-2]
                    pd.testing.assert_index_equal(scores.index, expected.index, check_names=False)
                    np.testing.assert_allclose(scores, expected, rtol=1e-6)
                    opens = reference_closes(task, "open")[scores.columns].loc[str(start):str(end)]
                    expected_labels = opens.shift(-2) / opens.shift(-1) - 1
                    pd.testing.assert_frame_equal(labels, expected_labels.iloc[:-2], check_names=False, check_freq=False)
                    np.testing.assert_array_equal(session.partition(stage).index.unique("date"), prices.index)
                    if stage == "validation":
                        self.assertNotIn("test", session.partitions)
            # Check the research tool after the hidden data has already been loaded.
            for day in ("2024-03-01", "2024-03-04", "2024-03-07", "2024-03-08"):
                with self.assertRaises(CandidateError):
                    run.gateway.get_market_bars(task.universe[0], day, day, columns=["close"])
            allowed = run.gateway.get_market_bars(task.universe[0], "2023-12-29", "2023-12-29", columns=["close"])
            self.assertEqual(allowed["rows"][0]["date"], "2023-12-29")

    def test_calendar_and_missing_quote_preserved(self):
        task = gap_task("factor", adjustment="none")
        symbol = task.universe[0]
        class MissingBar(Bars):
            def fetch(self, name, args):
                rows = super().fetch(name, args)
                if name == BARS and args["symbol"] == symbol:
                    return [r for r in rows if r.get("date") != "2024-03-01"]
                return rows

        session = Session(task, MissingBar(), lambda *args, **kwargs: None)
        history = session.history("validation").loc[symbol]
        self.assertTrue(pd.isna(history.loc["2024-03-01", "close"]))
        self.assertTrue(pd.isna(history.close.shift().loc["2024-03-04"]))
        self.assertNotIn(pd.Timestamp("2024-03-02"), history.index)
        short = task.model_copy(update={"validation": (date(2024, 3, 2), date(2024, 3, 4))})
        with self.assertRaisesRegex(DataUnavailable, "period too short"):
            Session(short, Bars(), lambda *a, **kw: None).history("validation")

    def test_portfolio_signals_and_trading_dates(self):
        task = gap_task("portfolio")
        session = Session(task, Bars(), lambda *a, **kw: None)
        close = reference_closes(task)
        symbol = task.universe[0]
        for stage in ("validation", "test"):
            start, end = getattr(task, stage)
            dates = close.loc[str(start):str(end)].index
            first = dates[0]
            from quant_bench.evaluation.portfolio.backtest import score
            panel = session.history(stage)
            history = panel.close.unstack("symbol")
            signals = -history.pct_change(5, fill_method=None)
            forecast = -float(close[symbol].pct_change(5).loc[first])
            def decide(day,state,limits,predictions):
                self.assertLessEqual(first,day)
                self.assertLess(day,dates[-2])
                if day == first:
                    self.assertEqual(state["cash"],task.portfolio.initial_cash)
                    self.assertAlmostEqual(predictions[symbol],forecast)
                    pd.testing.assert_series_equal(history[symbol].pct_change().loc[:day].tail(20),
                                                   close[symbol].pct_change().loc[:first].tail(20),
                                                   check_names=False,check_freq=False)
                return {symbol:0.2}
            with self.subTest(stage=stage):
                result = score(decide,panel,(start,end),task.portfolio,signals=signals)
                self.assertEqual(result["sessions"], len(dates)-2)
                self.assertGreater(result["mean_turnover"], 0)

    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires research image")
    def test_prediction_training_mount_and_daily_inference(self):
        for inputs in ("bars", "alpha158"):
            task = gap_task("prediction", prediction_inputs=inputs)
            close = reference_closes(task)
            symbol = task.universe[0]
            expected = {}
            for start, _ in (task.validation, task.test):
                past = close[symbol].loc[:str(start)]
                expected[str(start)] = (str(past.index[-2].date()), float(past.iloc[-2]),
                                        float(past.tail(5).mean() / past.iloc[-1]))
            entry = f"""def predict(history, as_of, symbols):
    assert history.date.max() == as_of and 'y' not in history
    stock = history[history.symbol == {symbol!r}]
    if as_of in {expected!r}:
        prior, prev_close, ma5 = {expected!r}[as_of]
        assert stock.iloc[-2].date == prior
        if 'close' in stock:
            assert abs(stock.iloc[-2].close - prev_close) < 1e-6
        else:
            assert abs(stock.iloc[-1].MA5 - ma5) < 1e-6
    return dict.fromkeys(symbols, 0.0)
"""
            filename = "bars.csv" if inputs == "bars" else "alpha158.csv"
            training = f"""import pandas as pd
from pathlib import Path
root = Path('/data/train')
assert [f.name for f in root.iterdir()] == [{filename!r}]
data = pd.read_csv(root / {filename!r})
assert data.date.max() == '2023-12-29'
assert data.loc[data.date.isin(sorted(data.date.unique())[-2:]), 'y'].isna().all()
if 'open' in data:
    grouped = data.groupby('symbol').open
    expected_y = grouped.shift(-2) / grouped.shift(-1) - 1
    pd.testing.assert_series_equal(data.y, expected_y, check_names=False)
Path('model').mkdir()
Path('model/predict.py').write_text({entry!r})
"""
            with self.subTest(inputs=inputs), tempfile.TemporaryDirectory() as root:
                run = Run(task, Bars(), root)
                try:
                    # Exercise training visibility even after the evaluator has cached all three stages.
                    run.session.history("test")
                    reply = run.dispatch("run_python", {"source": training}, "train")
                    self.assertEqual(reply["exit_code"], 0, reply)
                    trial = run.dispatch("trial", {"bundle_dir": "model"}, "trial")
                    self.assertEqual(trial["status"], "ok", trial)
                    run.dispatch("submit_final", {"candidate": 1}, "freeze")
                    result = run.finish("completed")
                    self.assertEqual(result["status"], "submitted", result)
                    from quant_bench.evaluation.prediction import score_bundle
                    frozen = score_bundle(task, run.session, run.report.path / "submission", run.research.image, "test", 90)
                    for period, metrics in [(task.validation, trial["metrics"]), (task.test, frozen)]:
                        prices = reference_closes(task, "open").loc[str(period[0]):str(period[1])]
                        labels = (prices.shift(-2) / prices.shift(-1) - 1).iloc[:-2]
                        self.assertEqual(metrics["pairs"], labels.size)
                        self.assertAlmostEqual(metrics["mse"], (labels ** 2).to_numpy().mean())
                finally:
                    run.close()
