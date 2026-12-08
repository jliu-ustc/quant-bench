import asyncio
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from quant_bench.contracts import CandidateError, DataUnavailable, Task
from quant_bench.data.session import Session
from quant_bench.evaluation.prediction import batches
from quant_bench.research.runtime import extract_snapshot
from quant_bench.runner import Run
from test_benchmark import ROOT, TestSkill, sample


class PredictionTests(unittest.TestCase):
    def test_python_budget_defaults_and_task_overrides(self):
        config = sample("prediction").model_dump(exclude={"max_python_calls"})
        self.assertEqual(Task.model_validate(config).max_python_calls, 15)
        self.assertEqual(Task.model_validate(dict(config, max_python_calls=30)).max_python_calls, 30)
        for invalid in (0, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Task.model_validate(dict(config, max_python_calls=invalid))
        with self.assertRaisesRegex(ValueError, "requires a prediction task"):
            Task.model_validate(dict(sample("portfolio").model_dump(), max_python_calls=2))

        with tempfile.TemporaryDirectory() as root:
            task = Task.model_validate(dict(config, max_python_calls=1))
            run = Run(task, TestSkill(), root)
            args = {"source": "raise RuntimeError()"}
            with patch.object(run.research, "start", side_effect=DataUnavailable("setup failed")):
                with self.assertRaises(DataUnavailable):
                    run.dispatch("run_python", args, "retry")
            with patch.object(run.research, "start"), patch(
                "quant_bench.research.runtime.capture", return_value=(1, b"RuntimeError", False)
            ) as execute:
                receipt = run.dispatch("run_python", args, "retry")
                self.assertEqual((receipt["exit_code"], receipt["remaining_python_calls"]), (1, 0))
                self.assertEqual(receipt, run.dispatch("run_python", args, "retry"))
                with self.assertRaisesRegex(CandidateError, "run_python budget exhausted"):
                    run.dispatch("run_python", args, "extra")
                self.assertEqual(execute.call_count, 1)
            result = run.finish("no_submission")
            self.assertEqual((result["python_calls"], result["research_budget"]["max_python_calls"]), (1, 1))

    def test_python_source_log(self):
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("prediction"), TestSkill(), root)
            path = run.report.path / "python.log"
            source = "# 原始脚本\nprint('hello')"
            with self.assertRaises(CandidateError):
                run.dispatch("run_python", {"source": ""}, "bad")
            self.assertFalse(path.exists())

            def before_container():
                self.assertIn(source, path.read_text())

            with patch.object(run.research, "start", side_effect=before_container), patch(
                "quant_bench.research.runtime.capture", return_value=(1, b"private output", False)
            ) as execute:
                for _ in range(2):
                    run.dispatch("run_python", {"source": source}, "one")
                run.dispatch("run_python", {"source": "print(2)"}, "two")
            self.assertEqual(execute.call_count, 2)
            text = path.read_text()
            self.assertEqual(text.count(source), 1)
            self.assertIn("call=2 ---\n" + source, text)
            self.assertIn("call=4 ---\nprint(2)", text)
            self.assertNotIn("private output", text)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_day_requests_and_targets(self):
        task = sample("prediction")
        train = Session(task, TestSkill(), lambda *a, **kw: None).partition("train")
        symbol = task.universe[0]
        dates = train.index.unique("date")[:6]
        train = train.loc[train.index.get_level_values("date").isin(dates)].copy()
        train.loc[(symbol, dates[3]), ["close", "open"]] = float("nan")
        requests = list(batches(train, (dates[2], dates[5])))
        self.assertEqual(len(requests), 2)
        _, first, truth = requests[0]
        self.assertIn(symbol, first["symbols"])
        self.assertTrue(pd.isna(truth[symbol]))
        self.assertNotIn(symbol, requests[1][1]["symbols"])
        for _, request, _ in requests:
            self.assertTrue(all(r["date"] <= request["as_of"] for r in request["rows"]))
            self.assertEqual(set(request["rows"][0]), {"symbol","date","open","high","low","close","volume"})
        self.assertEqual({r["date"] for r in requests[1][1]["rows"]}, {str(dates[3].date())})

    def test_entry_exit_and_missing_open_never_skip_a_session(self):
        from quant_bench.evaluation.metrics import open_to_open_returns
        dates = pd.bdate_range("2025-01-02", periods=7)
        index = pd.MultiIndex.from_product([["sh600000"], dates], names=["symbol", "date"])
        panel = pd.DataFrame({"open": [1., 10., 15., None, 12., 9., 90.], "close": 11.}, index=index)
        y = open_to_open_returns(panel, (dates[0], dates[5]))
        self.assertEqual(list(y.index), list(dates[:4]))
        self.assertAlmostEqual(y.iloc[0, 0], .5)
        self.assertTrue(y.iloc[1:3, 0].isna().all())
        self.assertAlmostEqual(y.iloc[3, 0], -.25)
        panel.loc[("sh600000", dates[0]), "close"] = None
        self.assertTrue(pd.isna(open_to_open_returns(panel).iloc[0, 0]))

    def test_missing_targets_are_a_data_error(self):
        task = sample("prediction")
        panel = Session(task, TestSkill(), lambda *a, **kw: None).partition("validation")
        dates = panel.index.unique("date")
        panel.loc[panel.index.get_level_values("date").isin(dates[::2]), "open"] = float("nan")
        with self.assertRaises(DataUnavailable):
            list(batches(panel, task.validation))

    def test_snapshot_rejects_links_and_parent_paths(self):
        for name, kind in [("../escape", tarfile.REGTYPE), ("weight.pt", tarfile.SYMTYPE)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w") as tar:
                    item = tarfile.TarInfo(name)
                    item.type = kind
                    tar.addfile(item)
                with self.assertRaises(CandidateError):
                    extract_snapshot(buf.getvalue(), Path(folder))


TREE_TRAIN = """
import pickle
from sklearn.tree import DecisionTreeRegressor
tree = DecisionTreeRegressor(max_depth=3, random_state=2).fit(x, y)
with open('tree/tree.pkl', 'wb') as out:
    pickle.dump(tree, out)
"""
TREE_INFER = """
import pickle
with open('tree.pkl', 'rb') as stream:
    model = pickle.load(stream)
def predict(history, as_of, symbols):
    assert 'y' not in history and history.date.max() == as_of
    today = history[history.date == as_of].set_index('symbol').loc[symbols]
    return dict(zip(symbols, model.predict(today[['close']].to_numpy())))
"""
TORCH_TRAIN = """
import torch
torch.manual_seed(4)
model = torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, 1))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(3):
    pred = model(torch.tensor(x, dtype=torch.float32))
    loss = (pred[:, 0] - torch.tensor(y, dtype=torch.float32)).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
torch.save(model.state_dict(), 'net/weights.pt')
"""
TORCH_INFER = """
import torch
from pathlib import Path
assert not Path('/data/train/bars.csv').exists()
assert not Path('/work/net').exists()
import os
assert os.statvfs('/bundle').f_flag & os.ST_RDONLY
model = torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.Tanh(), torch.nn.Linear(3, 1))
model.load_state_dict(torch.load('weights.pt', weights_only=True))
model.eval()
def predict(history, as_of, symbols):
    today = history[history.date == as_of].set_index('symbol').loc[symbols]
    with torch.inference_mode():
        scores = model(torch.tensor(today[['close']].to_numpy(), dtype=torch.float32))
    return dict(zip(symbols, scores.flatten().tolist()))
"""


@unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires the Docker research image")
class PredictionMCPTests(unittest.TestCase):
    def test_train_validate_freeze_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            frozen = asyncio.run(self._client(tmp))
            report, = Path(tmp).iterdir()
            result = json.loads((report / "test_execution.json").read_text())
            self.assertEqual(result["status"], "submitted")
            self.assertFalse((report / "result.json").exists())
            self.assertEqual(result["trial_count"], 5)
            self.assertEqual((result["python_calls"], result["research_budget"]["max_python_calls"]), (15, 15))
            self.assertEqual((result["usage"], result["usage_source"]), (1234, "mcp_client"))
            self.assertGreater(result["seconds"], 0)
            from quant_bench.research.runtime import bundle_digest
            self.assertEqual(frozen["sha256"], bundle_digest(report / "submission"))
            self.assertTrue((report / "submission/weights.pt").is_file())
            from quant_bench.data.session import Session
            from quant_bench.evaluation.prediction import score_bundle
            task = sample("prediction")
            panel = Session(task, TestSkill(), lambda *a, **kw: None)
            check = score_bundle(task, panel, report / "submission", json.loads((report / "quantbench/execution.json").read_text())["image"], "test", 90)
            self.assertGreater(check["pairs"], 0)

    async def _client(self, tmp):
        server_script = """
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'tests')
from test_benchmark import TestSkill, sample
from quant_bench.runner import Run
from quant_bench.research.gateway.mcp_server import serve
import json
class TestRun(Run):
    def _finish(self, *args):
        result = super()._finish(*args)
        (self.report.path / "test_execution.json").write_text(json.dumps(result))
        return result
run = TestRun(sample('prediction'), TestSkill(), sys.argv[1])
try:
    serve(run)
finally:
    run.close()
"""
        server = StdioServerParameters(command=sys.executable, args=["-c", server_script, tmp], cwd=str(ROOT))
        async with stdio_client(server) as (r, w), ClientSession(r, w) as client:
            public = await client.initialize()
            self.assertIn("execute Python up to 15 times", public.instructions)
            self.assertIn("primary metric is mean daily cross-sectional RankIC", public.instructions)
            self.assertEqual({t.name for t in (await client.list_tools()).tools}, {"run_python","trial","submit_final","get_market_bars","aggregate_result","compute_result","get_trading_calendar","summarize_market_bars"})

            async def call(name, **args):
                result = await client.call_tool(name, args, read_timeout_seconds=180)
                self.assertFalse(result.is_error, result.content)
                return json.loads(result.content[0].text)

            source = """
from pathlib import Path
import os
import pandas as pd
assert os.geteuid() != 0
assert os.statvfs('/data/train/bars.csv').f_flag & os.ST_RDONLY
assert {p.name for p in Path('/sys/class/net').iterdir()} == {'lo'}
rows = pd.read_csv('/data/train/bars.csv')
assert rows.date.max() < '2024' and rows.loc[rows.date == rows.date.max(), 'y'].isna().all()
rows = rows.dropna()
x, y = rows[['close']].to_numpy(), rows.y.to_numpy()
"""
            for directory, train, entry in [("tree", TREE_TRAIN, TREE_INFER), ("net", TORCH_TRAIN, TORCH_INFER)]:
                prepare = f"Path({directory!r}).mkdir()\nPath({directory!r}, 'predict.py').write_text({entry!r})\n"
                reply = await call("run_python", source=source + prepare + train)
                self.assertEqual(reply["exit_code"], 0, reply)
                self.assertGreater(reply["remaining_seconds"], 0)
            bad = await client.call_tool("trial", {"bundle_dir":"absent"})
            self.assertTrue(bad.is_error)
            one = await call("trial", bundle_dir="tree", request_id="tree-validation")
            self.assertEqual(one["status"], "ok", one)
            self.assertEqual(one["primary_metric"], "rank_ic")
            self.assertAlmostEqual(one["metrics"]["rmse_bps"]**2, one["metrics"]["mse_bps2"])
            self.assertEqual(one, await call("trial", bundle_dir="tree", request_id="tree-validation"))
            two = await call("trial", bundle_dir="net")
            self.assertEqual((two["candidate"], two["remaining"]), (2, 3))
            self.assertEqual(two["status"], "ok", two)
            changed = await call("run_python", source="open('net/predict.py','w').write('raise ValueError()')")
            self.assertEqual(changed["exit_code"], 0)
            self.assertEqual(changed["remaining_python_calls"], 12)
            for remaining in reversed(range(12)):
                args = {"source": "pass", "request_id": f"experiment-{remaining}"}
                receipt = await call("run_python", **args)
                self.assertEqual(receipt["remaining_python_calls"], remaining)
            self.assertEqual(receipt, await call("run_python", **args))
            # A sixteenth script must not overwrite the prepared tree bundle.
            blocked = await client.call_tool("run_python", {"source": "open('tree/predict.py','w').close()"})
            self.assertTrue(blocked.is_error)
            self.assertIn("run_python budget exhausted", blocked.content[0].text)
            bad = await call("trial", bundle_dir="net")
            self.assertEqual((bad["status"], bad["remaining"]), ("invalid_candidate", 2))
            self.assertTrue((await client.call_tool("submit_final", {"candidate":3})).is_error)
            for remaining in (1, 0):
                repeat = await call("trial", bundle_dir="tree")
                self.assertEqual(repeat["remaining"], remaining)
                self.assertEqual(repeat["metrics"], one["metrics"])
            self.assertTrue((await client.call_tool("trial", {"bundle_dir":"tree"})).is_error)
            final_args = {"candidate": 2, "request_id": "freeze-net"}
            invalid = await client.call_tool("submit_final", final_args, meta={"quant-bench/total_tokens": True})
            self.assertTrue(invalid.is_error)
            response = await client.call_tool("submit_final", final_args, read_timeout_seconds=180,
                                              meta={"quant-bench/total_tokens": 1234})
            self.assertFalse(response.is_error, response.content)
            frozen = json.loads(response.content[0].text)
            self.assertEqual(frozen, await call("submit_final", **final_args))
            self.assertEqual(frozen["status"], "frozen")
            self.assertNotIn("metrics", frozen)
        return frozen
