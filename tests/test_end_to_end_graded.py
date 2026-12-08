from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from quant_bench.contracts import Task, CandidateError
from quant_bench.evaluation.end_to_end import Utility, decision_stream, replacement_score, strict_replays
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation.portfolio import score
from quant_bench.walk_forward import expand


class GradedEndToEndTests(unittest.TestCase):
    def test_invalid_counterfactual_has_no_primary_score(self):
        def invalid(signals):
            raise CandidateError("weights exceed cap")
        self.assertIsNone(replacement_score(invalid, {})["portfolio_utility"])
        token = strict_replays.set(True)
        try:
            with self.assertRaises(CandidateError):
                replacement_score(invalid,{})
        finally:
            strict_replays.reset(token)

    def test_graded_matrix(self):
        tasks = [Task.load(p) for p in Path("tasks/end_to_end").glob("*.yaml")]
        assert len(tasks) == 12 and sum(len(expand(t)) for t in tasks) == 36
        for t in tasks:
            assert t.primary_metric == "portfolio_utility" and t.portfolio.max_turnover == .4
            assert (t.feature_library is None) == (t.end_to_end_level == "hard")


    def test_five_session_tail_changes_position_before_terminal_open(self):
        dates = pd.bdate_range("2025-07-01", periods=34)
        idx = pd.MultiIndex.from_product([["A","B","C"],dates],names=["symbol","date"])
        panel = pd.DataFrame(dict(open=10.,close=10.,raw_open=10.,volume=1e7,in_universe=True),index=idx)
        bounds = (dates[20],dates[-1])
        truth = open_to_open_returns(panel,bounds,horizon=5)
        features = panel[["open","close"]]
        # A member without a current quote still gets a prediction request.
        panel.loc[("C",dates[-4]),"close"] = np.nan
        def requests(data):
            return list(decision_stream(data,bounds,data[["open","close"]]))
        stream = requests(panel)
        assert all(set(req["symbols"]) == {"A","B","C"} and max(req["dates"]) <= req["as_of"]
                   for _,req,_ in stream)
        perturbed = panel.copy()
        perturbed.loc[(slice(None), dates[-4]),"open"] *= 2
        assert requests(perturbed)[:-2] == stream[:-2]
        tail = [day for day,_,_ in stream if day > truth.index[-1]]
        assert tail == list(dates[-6:-2])
        signals = pd.DataFrame({s:0. for s in "ABC"},index=[d for d,_,_ in stream])
        signals.loc[tail[-1],"B"] = 1.
        def decide(day, state, rules, forecasts):
            assert set(forecasts) == set(state["weights"])
            return {"B":.05} if forecasts["B"] else {}
        task = Task.load("tasks/end_to_end/us_5d_hard.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            result = score(None,panel,bounds,task.portfolio,strategy=decide,signals=signals,
                           monitor=Utility(),output=Path(tmp))
            trades = pd.read_parquet(Path(tmp)/"trades.parquet").query("buy > 0")
            assert set(trades.date) == {dates[-3]} and set(trades.execution_date) == {dates[-2]}
            assert result["fees"] > 0 and result["slippage_cost"] > 0
            nav = pd.read_parquet(Path(tmp)/"nav.parquet").nav
            daily = np.diff(np.r_[task.portfolio.initial_cash,nav.to_numpy()[1:]]) / np.r_[task.portfolio.initial_cash,nav.to_numpy()[1:-1]]
            assert np.isclose(result["portfolio_utility"],252*(daily.mean()-2*daily.var(ddof=1)))

