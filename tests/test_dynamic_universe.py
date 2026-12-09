"""Point-in-time selection, daily decisions and execution at an index change."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from quant_bench.contracts import CandidateError, DataUnavailable, MissingCapability, Task
from quant_bench.data.session import Session, member_rows
from quant_bench.data.snapshot.store import LocalSnapshotStore
from quant_bench.evaluation.portfolio.controls import allocate
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.evaluation.metrics import open_to_open_returns
from quant_bench.evaluation.portfolio.backtest import score
from quant_bench.evaluation.prediction import batches, score_bundle
from quant_bench.research.protocol import instructions


def equal_weight(day, account, limits, signals):
    return allocate("equal", day, None, account, limits, signals)


class DynamicUniverseTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.store = LocalSnapshotStore.__new__(LocalSnapshotStore)
        self.store.root = Path(tmp)
        self.store.max_cutoff_date = None
        (Path(tmp) / "market").mkdir()
        self.days = pd.bdate_range("2025-01-02", periods=15, name="date")
        d = self.days.date
        self.d = d
        self.store.calendar = lambda market: self.days
        self.store.manifest = SimpleNamespace(snapshot_sha256="test")
        rows = [("cn", "csi300", s, d[0], d[-1]) for s in ("sh600001", "sh600002")]
        rows += [("cn", "csi500", "sh600003", d[0], d[9]),
                 ("cn", "csi500", "sh600004", d[10], d[-1]),
                 ("cn", "csi500", "sh600001", d[0], d[-1])]
        pd.DataFrame(rows, columns=["market", "universe", "symbol", "start_date", "end_date"]).to_parquet(
            Path(tmp) / "market/universe_membership.parquet", index=False)
        self.task = Task.model_validate(dict(
            id="index-change", version=2, kind="portfolio", market="cn", objective="Allocate",
            universe="csi300+csi500", train=(d[0], d[3]), validation=(d[4], d[6]), test=(d[7], d[14]),
            signal_time="after_close_Asia/Shanghai", horizon=1, adjustment={"research": "hfq"},
            portfolio=dict(initial_cash=1000, max_turnover=2, max_weight=1, buy_fee=0, sell_fee=.01,
                           price_limits="directional")))
        self.store.load_market_panels = self.panels
        self.session = Session(self.task, None, lambda *a, **k: None, snapshot_store=self.store)

    def panels(self, symbols, dates, **kw):
        idx = pd.MultiIndex.from_product([symbols, dates], names=["symbol", "date"])
        panel = pd.DataFrame(10., index=idx, columns=["close", "high", "low", "open", "volume", "raw_open"])
        panel["suspended"] = False
        return panel, None

    def test_union_asof_and_no_future_roster(self):
        train = self.session.partition("train")
        self.assertEqual(len(train), 12)
        self.assertNotIn("sh600004", train.index.get_level_values("symbol"))
        self.assertNotIn("sh600004", instructions(self.task))
        self.assertIn("csi300+csi500", instructions(self.task))
        self.assertEqual(len(self.session.partition("test")), 8 * 4)
        for day, mask in self.session.membership("test").iterrows():
            expected = set().union(*(set(self.store.universe_members(k, day.date()).symbol)
                                     for k in ("csi300", "csi500")))
            self.assertEqual(set(mask.index[mask]), expected)
        with self.assertRaises(DataUnavailable):
            self.store.membership_panel("csi300+unknown", self.days, market="cn")
        with self.assertRaises(DataUnavailable):
            Session(self.task, None, lambda *a: None)
        with self.assertRaises(ValueError):
            Task.model_validate(dict(self.task.model_dump(), universe="sp500"))

    def test_single_index_excludes_other_index_and_removed_members(self):
        for index in ("csi300", "csi500"):
            task = Task.model_validate(dict(self.task.model_dump(), universe=index))
            session = Session(task, None, lambda *a: None, snapshot_store=self.store)
            for day, mask in session.membership("test").iterrows():
                allowed = set(self.store.universe_members(index, day.date()).symbol)
                self.assertEqual(set(mask.index[mask]), allowed)
            membership = session.membership("test")
            if index == "csi300":
                self.assertNotIn("sh600003", membership.columns)
            else:
                self.assertTrue(membership.loc[self.days[9], "sh600003"])
                self.assertFalse(membership.loc[self.days[10], "sh600003"])

    def test_labels_history_and_prediction_do_not_depend_on_tomorrow_membership(self):
        panel = self.session.history("test")
        d = self.days
        old, new = "sh600003", "sh600004"
        panel.loc[(old, d[11]), "open"] = 11.
        panel.loc[(new, d[9]), "close"] = 7.
        truth = open_to_open_returns(panel, self.task.test)
        self.assertAlmostEqual(truth.at[d[9], old], .1)
        self.assertTrue(np.isnan(truth.at[d[9], new]))
        self.assertTrue(np.isnan(truth.at[d[10], old]))
        self.assertEqual(formula("Ref($close, 1)", panel).at[d[10], new], 7.)
        public = member_rows(panel)
        self.assertNotIn((new, d[9]), public.index)
        self.assertNotIn((old, d[10]), public.index)
        requests = {day: req for day, req, _ in batches(panel, self.task.test)}
        self.assertNotIn(new, requests[d[9]]["symbols"])
        self.assertIn(new, requests[d[10]]["symbols"])
        self.assertNotIn(old, requests[d[10]]["symbols"])
        self.assertFalse(any(r["symbol"] == new for day, req in requests.items() if day < d[10]
                             for r in req["rows"]))

    def test_saved_signals_have_no_placeholder_rows_outside_membership(self):
        panel = self.session.history("test")
        truth = open_to_open_returns(panel, self.task.test)
        pred = truth.copy()
        folder = self.store.root
        with patch("quant_bench.evaluation.prediction.container", return_value=nullcontext("test")), \
             patch("quant_bench.evaluation.prediction.infer", new=AsyncMock(return_value=(pred, truth))):
            score_bundle(self.task, self.session, folder, "test", "test", 30, output=folder)
        saved = pd.read_parquet(folder / "signals.parquet")
        self.assertFalse(saved.pred_return.isna().any())
        self.assertEqual(len(saved), int(truth.notna().sum().sum()))
        self.assertTrue(all(panel.at[(s, d), "in_universe"] for d, s in zip(saved.date, saved.symbol)))

    def test_removal_cancels_orders_and_blocked_exits_keep_nav(self):
        d, old, new = self.days, "sh600003", "sh600004"
        panel = self.session.history("test")
        panel.loc[(old, d[10]), "suspended"] = True
        panel.loc[(old, d[11]), "limit_down"] = 10.
        panel.loc[(old, d[12]), "open"] = 12.
        seen = {}

        def decide(day, state, rules, signals):
            seen[day] = state
            self.assertEqual(set(signals), set(state["weights"]))
            return {old: 1.} if old in state["weights"] else {}

        signals = pd.DataFrame(1., index=d, columns=panel.index.unique("symbol"))
        result = score(decide, panel, self.task.test, self.task.portfolio,  signals=signals)
        self.assertNotIn(new, seen[d[9]]["weights"])
        self.assertNotIn(new, seen[d[9]]["fills"])
        self.assertNotIn(old, seen[d[10]]["weights"])
        self.assertEqual(seen[d[10]]["exit_weights"][old], 1.)
        self.assertEqual(seen[d[11]]["cash"], 0.)
        self.assertEqual(seen[d[12]]["cash"], 1188.)
        self.assertEqual(result["fees"], 12.)
        self.assertEqual(result["unliquidated_exits"], {})
        with self.assertRaises(CandidateError):
            score(lambda *args: {new: .1}, panel, self.task.test, self.task.portfolio)

    def test_missing_exit_quote_does_not_create_cash_or_skip_active_errors(self):
        panel = self.session.history("test")
        old = "sh600003"
        panel.loc[(old, slice(self.days[10], None)), ["open", "close"]] = np.nan
        result = score(equal_weight, panel, self.task.test, self.task.portfolio)
        self.assertGreater(result["unliquidated_exits"][old], 0.)
        panel.loc[("sh600001", self.days[8]), "open"] = np.nan
        with self.assertRaises(MissingCapability):
            score(equal_weight, panel, self.task.test, self.task.portfolio)
