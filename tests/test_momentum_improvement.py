from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_bench.contracts import Task, required_files
from quant_bench.evaluation.diagnosis import momentum
from quant_bench.evaluation.portfolio import backtest
from quant_bench.harbor.matrix import freeze
from quant_bench.run_config import resource_root


class MomentumImprovementTests(unittest.TestCase):
    def setUp(self):
        self.task = Task.load(resource_root() / "Legacy/tasks/strategy_improvement/momentum_us_easy/task.yaml")

    def test_mirrored_prices_and_exposure_gate(self):
        names = [f"S{i:03}" for i in range(100)]
        days = pd.bdate_range("2023-01-02", periods=260)
        panel, positive = momentum.scenario(names, days, 41, False)
        swapped, reversed_mask = momentum.scenario(names, days, 41, True)
        np.testing.assert_array_equal(positive, ~reversed_mask)
        np.testing.assert_allclose(np.sort(panel.close.to_numpy()), np.sort(swapped.close.to_numpy()))
        np.testing.assert_equal(panel.volume.to_numpy(), swapped.volume.to_numpy())

        def trusted_replay(task, method, image, bars, bounds, deadline, *, monitor):
            closes = bars.close.unstack("symbol")
            def decide(day, state, limits, signals):
                current = pd.Series(state["weights"])
                returns = closes.loc[:day].iloc[-1] / closes.loc[:day].iloc[-81] - 1
                ordered = returns.sort_values(ascending=(method == "reverse")).index
                if method == "fixed":
                    ordered = current.index
                cap = .01 if method == "tiny" else 1.
                n = len(current) if method == "equal" else len(current) // 4
                desired = pd.Series(0., index=current.index)
                if method != "cash":
                    desired.loc[ordered[:n]] = cap / n
                delta = desired - current
                scale = min(1., limits["max_turnover"] / max(1e-10, delta.abs().sum()))
                return (current + scale*delta).to_dict()
            return backtest.score(decide, bars, bounds, task.portfolio, monitor=monitor)
        with patch.object(momentum, "replay", side_effect=trusted_replay):
            for method in ("momentum", "cash", "equal", "fixed", "reverse", "tiny"):
                with self.subTest(method=method):
                    self.assertEqual(momentum.check_intent(self.task, method, None, panel, "validation", 0),
                                     method == "momentum")

    def test_intent_failure_with_positive_returns_is_unscored(self):
        session = SimpleNamespace(history=lambda _: None, confirmed_open_halt=None)
        answer = Path("candidate")
        def replay(task, bundle, *args, **kwargs):
            if bundle != answer:
                self.assertEqual((bundle / "strategy.py").stat().st_mode & 0o777, 0o444)
            return {"sr": 2. if bundle == answer else 1.}
        with patch.object(momentum, "replay", side_effect=replay), patch.object(momentum, "check_intent", return_value=False):
            for stage, key in (("validation", "delta_sr"), ("test", "median_delta_sr")):
                result = momentum.score_momentum(self.task, session, answer, "image", stage, 0, None)
                self.assertFalse(result["intent_passed"])
                self.assertIsNone(result[key])
                if stage == "test":
                    self.assertEqual([w["delta_sr"] for w in result["windows"]], [1., 1., 1.])

    def test_freeze_and_reference_identity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "frozen"
            freeze(self.task, folder)
            frozen = Task.load(folder / "task.yaml")
            self.assertEqual(frozen.public_log, self.task.public_log)
            self.assertEqual(required_files(frozen), ("strategy.py",))
            self.assertEqual(momentum.rules_digest(self.task), momentum.rules_digest(frozen))
            changed = frozen.model_copy(update={"baseline": frozen.baseline + "\n# revision"})
            self.assertNotEqual(momentum.rules_digest(changed), momentum.rules_digest(frozen))
