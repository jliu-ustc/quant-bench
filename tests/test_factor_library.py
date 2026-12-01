import asyncio
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from quant_bench.contracts import CandidateError, Task
from quant_bench.data.policy import BARS, CALENDAR
from quant_bench.data.session import Session
from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.library_metrics import compare, nearest
from quant_bench.factor_library import FactorLibrary, admission_decision, definition, quality, read
from quant_bench.report import summarize_usage
from quant_bench.runner import Run
from test_benchmark import ROOT

SOURCE = "($open-$low)/$open"


def task():
    return Task.load(ROOT/"tasks/factor/cn_001_library_smoke.yaml")


class SignalSkill:
    """The lower wick on day t predicts t+1. Independent wicks and volumes vary by stock."""
    def __init__(self, reverse_after=None):
        self.days = pd.bdate_range("2022-01-01", "2026-12-31")
        self.rows = {}
        self.bar_ends = []
        for i, symbol in enumerate(task().universe):
            rng = np.random.default_rng(i + 53)
            n = len(self.days)
            wick = rng.uniform(.01, .06, n)
            ret = np.r_[0, wick[:-1] - .035] * .3
            if reverse_after:
                ret[self.days >= reverse_after] *= -1
            close = 20 * np.cumprod(1 + ret)
            opening = close * (1 + rng.uniform(-.004, .004, n))
            self.rows[symbol] = pd.DataFrame({"date": self.days.strftime("%Y-%m-%d"), "open": opening,
                "close": close, "low": opening*(1-wick), "high": opening*(1+rng.uniform(.01,.1,n)),
                "volume": rng.integers(200, 9999, n)}, index=self.days)

    def fetch(self, name, args):
        if name == CALENDAR:
            return [{"trade_date": str(d.date())} for d in self.days]
        if name == "stock_dividend_cninfo":
            return []
        assert name == BARS
        if args.get("adjust") == "hfq-factor":
            return [{"date":"1990-01-01", "hfq_factor":1}]
        self.bar_ends.append(args["end_date"])
        return self.rows[args["symbol"]].loc[args["start_date"]:args["end_date"]].to_dict("records")


class LibraryTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.lib = FactorLibrary(self.root/"library")
        self.skill = SignalSkill()
        self.task = task()

    def start(self, batch, task=None, version=None, skill=None):
        run = Run(task or self.task, skill or self.skill, self.root/"runs", factor_batch=batch,
                  library_dir=self.lib.root, library_version=version)
        self.addCleanup(run.close)
        return run

    def test_perfect_synthetic_signal_through_scoring_and_publication(self):
        run = self.start("perfect")
        trial = run.dispatch("trial", {"source": SOURCE}, "trial")
        run.dispatch("submit_final", {"candidate": trial["candidate"]}, "freeze")
        result = run.finish("completed")
        self.assertEqual(result["evaluator"], "factor-library-1.1-hfq")
        screening = read(run.report.path / result["factor_screening"])
        decision = self.lib.publish("perfect", self.skill)["decisions"][run.report.path.name]
        self.assertEqual(decision["status"], "added")
        self.assertEqual(screening["validation"], trial["metrics"])
        for metrics in (result["metrics"], screening["validation"], screening["admission"],
                        decision["validation"], decision["admission"]):
            self.assertAlmostEqual(metrics["ic"], 1)
            self.assertAlmostEqual(metrics["rank_ic"], 1)
            self.assertLessEqual(metrics["ic_daily_std"], 1e-10)
            self.assertLessEqual(metrics["rank_ic_daily_std"], 1e-10)
            self.assertEqual((metrics["icir"], metrics["rank_icir"]), (0, 0))

    def test_old_batch_publication_and_separate_score_groups(self):
        run = self.start("old")
        run.dispatch("submit_final", {"source": SOURCE}, "freeze")
        result = run.finish("completed")
        # Recreate the persisted contract and report layout of a pre-fix batch.
        batch_path = self.lib.root / "batches/old/batch.json"
        batch = read(batch_path)
        batch["contract"]["evaluator"] = "factor-library-1-hfq"
        batch_path.write_text(json.dumps(batch))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.start("old")
        old_evidence = self.lib.publish("old", self.skill)["decisions"][run.report.path.name]
        self.assertEqual(old_evidence["status"], "added")
        self.assertGreater(old_evidence["admission"]["icir"], 1e10)
        self.assertNotIn("ic_daily_std", old_evidence["admission"])
        old_report = self.root / "runs/historical"
        old_report.mkdir()
        (old_report / "result.json").write_text(json.dumps(dict(
            result, evaluator=batch["contract"]["evaluator"], metrics=old_evidence["admission"])))
        groups = summarize_usage(self.root / "runs", include_scores=True)["scores_by_task_and_evaluator"][self.task.id]
        for version, expected in [(result["evaluator"], 0), ("factor-library-1-hfq", old_evidence["admission"]["icir"])]:
            group = groups[version]["by_library_version"][result["library_version"]]
            self.assertEqual(group["metrics"]["icir"], {"runs": 1, "mean": expected})

    def test_similarity_and_pairwise_upgrade(self):
        data = pd.DataFrame(np.tile([1., 1., 4., 2., 5., 3.], (100,1)))
        available = data.notna()
        for right, expected in ((data,1), (2*data,1), (-data,-1)):
            row = compare(data, right, available, data)
            self.assertAlmostEqual(row["correlation"],expected)
        switching = data.copy()
        switching.iloc[:50] *= -1
        self.assertAlmostEqual(compare(data, switching, available, data)["correlation"],0)
        for broken in (data*0, data.mask(data.index.to_numpy()[:,None] * np.ones((1,6)) < 11)):
            self.assertIsNone(compare(data, broken, available, data)["correlation"])
        partial = data.copy()
        partial.iloc[:, :2] = np.nan
        self.assertEqual(compare(data, partial, available, data)["valid_days"], 0)
        row = {"id":"a", "name":"a", "correlation":-.8, "reference_rank_ic":-.04, "candidate_rank_ic":.045,
               "valid_days":90}
        self.assertEqual(admission_decision([row]), ("upgraded","improved_related_factors",["a"]))
        self.assertEqual(admission_decision([row,dict(row,id="b",reference_rank_ic=-.045)])[0], "rejected")
        self.assertEqual(admission_decision([dict(row,reference_rank_ic=None)])[0], "rejected")
        self.assertEqual(nearest([dict(row,correlation=None)])["status"], "indeterminate")
        masked = data.copy()
        masked.iloc[:,0] = np.nan
        matched = compare(data, -data, available, masked)
        self.assertAlmostEqual(matched["candidate_rank_ic"], 1)
        self.assertAlmostEqual(matched["reference_rank_ic"], -1)
        self.assertTrue(quality({"eligibility":"eligible","valid_days":60,"rank_ic":.02}))
        for days, score in [(59,.02),(60,-.03),(60,.0199)]:
            self.assertFalse(quality({"eligibility":"eligible","valid_days":days,"rank_ic":score}))

    def test_independent_windows_and_continuous_history(self):
        with self.assertRaises(ValueError):
            Task.model_validate(dict(self.task.model_dump(), admission=self.task.test))
        gaps = Task.model_validate(dict(self.task.model_dump(), admission=["2024-03-04","2024-05-31"]))
        session = Session(gaps, self.skill, lambda *a, **kw: None)
        for stage, date, previous in [("admission","2024-03-04","2024-03-01"),("test","2024-07-01","2024-06-28")]:
            panel = session.history(stage)
            ref = formula("Ref($close,1)",panel)
            self.assertAlmostEqual(ref.loc[date].iloc[0], panel.close.unstack("symbol").loc[previous].iloc[0], places=5)
        original = self.start("original")
        changed = self.start("changed", skill=SignalSkill("2024-01-01"))
        self.assertEqual(original.dispatch("trial",{"source":SOURCE},"trial"),changed.dispatch("trial",{"source":SOURCE},"trial"))
        self.assertNotIn("admission", self.task.public_config())
        self.assertNotIn("test", self.task.public_config())

    def test_publish_order_cutoff_hidden_independence_and_retry(self):
        def experiment(name, order, skill):
            self.lib = FactorLibrary(self.root/name)
            runs = [self.start("batch", skill=skill) for _ in order]
            base = runs[0].library.version
            self.assertEqual(len(runs[0].library.listing()["factors"]),6)
            self.assertRaises(CandidateError,runs[0].library.listing,0,101)
            with self.assertRaisesRegex(ValueError,"active"):
                self.lib.publish("batch",skill)
            hidden = {}
            for run, source in zip(runs,order):
                receipt = run.dispatch("submit_final",{"source":source},"freeze")
                self.assertEqual(receipt, run.dispatch("submit_final",{"source":source},"freeze"))
                result = run.finish("completed")
                self.assertEqual(result["status"],"scored")
                hidden[source] = result["metrics"]["rank_ic"]
            skill.bar_ends.clear()
            import quant_bench.factor_library as library
            real_save = library.save
            def interrupt(path, value):
                if path.name == "catalog.json":
                    raise OSError("interrupted commit")
                real_save(path,value)
            with patch.object(library,"save",side_effect=interrupt), self.assertRaisesRegex(OSError,"interrupted"):
                self.lib.publish("batch",skill)
            publication = self.lib.publish("batch",skill)
            self.assertEqual(self.lib.publish("batch",None),publication)
            self.assertLessEqual(max(skill.bar_ends), "20240630")
            self.assertNotEqual(publication["version"], base)
            accepted = [v for v in publication["decisions"].values() if v["status"] in ("added","upgraded")]
            self.assertEqual(len(accepted),1)
            self.assertAlmostEqual(accepted[0]["admission"]["rank_ic"],1)
            return base, publication["version"], hidden

        sources = [SOURCE,"2*("+SOURCE+")","( "+SOURCE+" )"]
        base, first, scores = experiment("first",sources,self.skill)
        other_base, second, reversed_scores = experiment("other",list(reversed(sources)),SignalSkill("2024-07-01"))
        self.assertEqual((base,first),(other_base,second))
        self.assertGreater(scores[SOURCE],.99)
        self.assertLess(reversed_scores[SOURCE],-.99)
        with self.assertRaisesRegex(ValueError,"cutoff"):
            self.start("future",version=first)
        old = self.start("old",version=base)
        self.assertEqual(old.library.version,base)
        old.close()
        with self.assertRaisesRegex(ValueError,"advanced"):
            self.lib.publish("old",self.skill)
        later = Task.model_validate(dict(self.task.model_dump(), train=["2023-01-01","2024-06-30"],
            validation=["2024-07-01","2024-12-31"],admission=["2025-01-01","2025-06-30"],test=["2025-07-01","2025-12-31"]))
        fresh = self.start("next",task=later)
        self.assertEqual(fresh.library.version,first)
        ids = [f["id"] for f in fresh.dispatch("list_reference_factors",{},"list")["factors"]]
        self.assertTrue(any(definition(s)["id"] in ids for s in sources))
        with self.assertRaisesRegex(ValueError,"mismatch"):
            self.start("next", task=self.task)
        old_again = self.start("historical")
        self.assertEqual(old_again.library.version,base)
        self.assertEqual(6,len(old_again.library.members))
        group = summarize_usage(self.root/"runs",include_scores=True)["scores_by_task_and_evaluator"]
        self.assertIn(base,group[self.task.id][self.task.evaluator_version]["by_library_version"])

    def test_publish_upgrades_and_retains_old_snapshot(self):
        weaker = SOURCE + "+0.021*$volume/10000"
        first = self.start("weak")
        first.dispatch("submit_final", {"source":weaker}, "freeze")
        first.finish("completed")
        v1 = self.lib.publish("weak", self.skill)["version"]
        later = Task.model_validate(dict(self.task.model_dump(), train=["2023-01-01","2024-06-30"],
            validation=["2024-07-01","2024-12-31"],admission=["2025-01-01","2025-06-30"],test=["2025-07-01","2025-12-31"]))
        strong = self.start("strong", task=later)
        trial = strong.dispatch("trial", {"source":SOURCE}, "trial")
        strong.dispatch("submit_final", {"candidate":trial["candidate"]}, "freeze")
        strong.finish("completed")
        pub = self.lib.publish("strong", self.skill)
        decision = pub["decisions"][strong.report.path.name]
        self.assertEqual(decision["status"], "upgraded")
        old_id = definition(weaker)["id"]
        self.assertIn(old_id, decision["replaced"])
        self.assertIn(old_id, self.lib.snapshot(v1)["members"])
        self.assertNotIn(old_id, self.lib.snapshot(pub["version"])["members"])
        replay = self.start("replay", task=later, version=v1)
        self.assertEqual(trial, replay.dispatch("trial", {"source":SOURCE}, "trial"))

    def test_cli_publication_even_if_hidden_scoring_fails(self):
        from quant_bench import cli
        run = self.start("cli")
        run.dispatch("submit_final", {"source":SOURCE}, "freeze")
        score = run.score
        def fail_hidden(source, stage):
            if stage == "test":
                raise CandidateError("test-only failure")
            return score(source, stage)
        with patch.object(run, "score", side_effect=fail_hidden):
            result = run.finish("completed")
        self.assertEqual(result["scoring_status"], "failed")
        screening = read(run.report.path / result["factor_screening"])
        self.assertTrue(quality(screening["validation"]))
        self.assertTrue(quality(screening["admission"]))
        def cli_json(*args):
            out = io.StringIO()
            with patch.object(sys, "argv", ["quant-bench", *args]), redirect_stdout(out):
                cli.main()
            return json.loads(out.getvalue())
        with patch.object(cli, "OnlineSkill", return_value=self.skill):
            pub = cli_json("library", "publish", "--batch", "cli", "--library-dir", str(self.lib.root))
        self.assertEqual(pub["decisions"][run.report.path.name]["status"],"added")
        self.assertEqual(cli_json("show", str(run.report.path))["admission_decision"]["status"],"added")

    def test_mcp_trial_direct_and_publication(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        code = """import sys
sys.path[:0] = ['src','tests']
from test_factor_library import task, SignalSkill
from quant_bench.runner import Run
from quant_bench.research.mcp import serve
run = Run(task(), SignalSkill(), sys.argv[1], library_dir=sys.argv[2],factor_batch='mcp')
try: serve(run)
finally: run.close()
"""
        async def client():
            server = StdioServerParameters(command=sys.executable, args=["-c",code,str(self.root/"runs"),str(self.lib.root)],cwd=str(ROOT))
            async with stdio_client(server) as (r,w), ClientSession(r,w) as session:
                info = await session.initialize()
                self.assertIn("list_reference_factors",info.instructions)
                self.assertNotIn(str(self.task.admission[1]),info.instructions)
                self.assertIn("list_reference_factors",[t.name for t in (await session.list_tools()).tools])
                async def call(name,args):
                    answer=await session.call_tool(name,args)
                    self.assertFalse(answer.is_error,answer.content)
                    return json.loads(answer.content[0].text)
                self.assertEqual(len((await call("list_reference_factors",{"offset":1,"limit":2}))["factors"]),2)
                self.assertIn("library_similarity",(await call("trial",{"source":"$close"}))["metrics"])
                self.assertEqual((await call("submit_final",{"source":SOURCE}))["status"],"frozen")
        asyncio.run(client())
        pub = self.lib.publish("mcp",self.skill)
        self.assertEqual(next(iter(pub["decisions"].values()))["status"],"added")
