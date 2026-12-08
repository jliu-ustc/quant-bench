import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
from quant_bench.contracts import Task, CandidateError, DataUnavailable, DataConflict
import asyncio
from quant_bench.research.gateway.mcp_server import build_server
from quant_bench.research.protocol import instructions
from quant_bench.data.policy import CALENDAR
from quant_bench.data.session import Session
from quant_bench.evaluation import evaluate
from quant_bench.evaluation.execution import Worker
from quant_bench.evaluation.factor import formula
from quant_bench.evaluation.metrics import rank_metrics, performance
from quant_bench.report import Report, summarize_usage
from quant_bench.runner import Run

ROOT = Path(__file__).resolve().parents[1]


def research_gateway(task, corpus=None):
    from quant_bench.research.gateway import GatewayConfig, ResearchGateway

    config = GatewayConfig(research_deadline=task.research_deadline,
                           allowed_sources=task.research_sources, universe=frozenset(task.universe),
                           cache_mode="offline_only" if corpus else "read_write", enable_market_tools=False)
    return ResearchGateway(config, corpus=corpus)


def public_tools(task):
    with tempfile.TemporaryDirectory() as tmp:
        run = Run(task, TestSkill(), tmp)
        try:
            return [tool.name for tool in asyncio.run(build_server(run).list_tools())]
        finally:
            run.close()


class TestSkill:
    """Deterministic prices exclusively for tests."""
    def fetch(self, name, args):
        dates = pd.bdate_range("2022-12-01","2024-12-31")
        if name == CALENDAR:
            return [{"trade_date":str(day.date())} for day in dates]
        if name == "stock_dividend_cninfo":
            return []
        if args.get("adjust") == "hfq-factor":
            return [{"date": "1990-01-01", "hfq_factor": 1.0}]
        seed = int(hashlib.sha256(args["symbol"].encode()).hexdigest()[:6],16)
        rng = np.random.default_rng(seed)
        prices = 20*np.cumprod(1+rng.uniform(-.02,.02,len(dates)))
        return [{"date":str(day.date()),"open":float(p)*.99,"close":float(p),
                 "low":float(p)*.98,"high":float(p)*1.01,"volume":10000,
                 "limit_up":float(p)*1.1,"limit_down":float(p)*.9}
                for day,p in zip(dates,prices) if args["start_date"] <= day.strftime("%Y%m%d") <= args["end_date"]]


def sample(kind):
    return Task.load(ROOT/f"tests/tasks/{kind}/cn_001.yaml")


class BenchmarkTests(unittest.TestCase):
    def test_public_tasks_load_with_distinct_ids(self):
        ids = set()
        for kind in ("factor", "portfolio", "prediction", "diagnosis", "end_to_end"):
            files = sorted(p for group in ("tasks", "examples") for p in (ROOT/group/kind).glob("*.yaml"))
            self.assertTrue(files, kind)
            for path in files:
                with self.subTest(path=path.name):
                    task = Task.load(path)
                    self.assertEqual(task.kind, kind)
                    self.assertNotIn(task.id, ids)
                    ids.add(task.id)

    def test_graded_matrices_exclude_examples(self):
        from quant_bench.harbor import load_json, package_id, task_source
        official = set((ROOT / "tasks").rglob("*.yaml"))
        examples = set((ROOT / "examples").rglob("*.yaml"))
        self.assertTrue(examples)
        published = set()
        for name in ("harbor-audit-18", "harbor-factor-12"):
            for row in load_json(ROOT / "harbor" / (name + ".json"))["tasks"]:
                path = task_source(package_id(ROOT / row["path"]))
                self.assertIn(path, official)
                published.add(path)
        self.assertEqual(published, {p for p in official if p.parent.name in ("factor", "diagnosis")})
        for path in examples:
            old = ROOT / "tasks" / path.relative_to(ROOT / "examples")
            self.assertFalse(old.exists())
            self.assertEqual(Task.load(old).model_dump(), Task.load(path).model_dump())

    def test_public_price_and_submission_instructions(self):
        for kind in ("factor", "portfolio", "prediction"):
            task = sample(kind)
            prompt = instructions(task)
            self.assertIn("backward-adjusted prices (hfq)", prompt)
            self.assertIn(str(task.train[1]), prompt)
            self.assertNotIn(str(task.test[0]), prompt)
            self.assertIn("submit_final(candidate=N)", prompt)
            self.assertEqual("submit_final(source=...)" in prompt, kind != "prediction")
            self.assertEqual("unadjusted opening price" in prompt, kind == "portfolio")
            self.assertEqual("run_python" in public_tools(task), kind == "prediction")
        raw = sample("factor").model_copy(update={"adjustment": "none", "max_trials": 0})
        self.assertIn("unadjusted prices (none)", instructions(raw))
        self.assertNotIn("backward-adjusted", instructions(raw))
        self.assertIn("zero validation trials", instructions(raw))

    def test_mcp_tools_match_prediction_inputs_and_research_sources(self):
        market = {"get_trading_calendar", "summarize_market_bars", "get_market_bars", "compute_result", "aggregate_result"}
        expected = market | {"trial", "submit_final", "run_python"}
        task = Task.load(ROOT / "tests/tasks/prediction/alpha158_cn_001.yaml")
        self.assertEqual(set(public_tools(task)), expected)
        task = Task.load(ROOT / "tests/tasks/prediction/alpha158_cn_001_research.yaml")
        self.assertEqual(set(public_tools(task)), expected | {"read_document", "search_papers", "search_news", "browse_code"})
        self.assertIn("/data/train/alpha158.csv", instructions(task))
        self.assertIn("get_market_bars", instructions(task))

    def test_run_names_and_mixed_history(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("f" * 32, "prediction_" + "a" * 32):
                legacy = Path(root) / name
                legacy.mkdir()
                (legacy / "result.json").write_text('{"status":"no_submission"}')
            for kind in ("factor", "prediction", "portfolio"):
                run = Run(sample(kind), TestSkill(), root)
                self.assertRegex(run.report.path.name, rf"^{kind}_[0-9]{{8}}_[0-9]{{6}}$")
                run.finish("no_submission")
            self.assertEqual(summarize_usage(Path(root))["runs_with_result"], 5)
            self.assertTrue(legacy.is_dir())

    def test_concurrent_run_names_are_unique_without_suffixes(self):
        task = sample("factor")
        gate = Barrier(3)
        with tempfile.TemporaryDirectory() as root:
            def reserve(_):
                gate.wait()
                return Report(root, task).path

            with ThreadPoolExecutor(3) as pool:
                paths = list(pool.map(reserve, range(3)))
            self.assertEqual(len(set(paths)), 3)
            for path in paths:
                self.assertRegex(path.name, r"^factor_[0-9]{8}_[0-9]{6}$")
                self.assertTrue((path / "task.json").is_file())

    def test_budget_freeze_and_retry(self):
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"), TestSkill(), root)
            for i in range(5):
                response = run.dispatch("trial", {"source":"Ref($close,-1)"}, str(i))
                self.assertEqual(response["status"], "invalid_candidate")
                self.assertEqual(run.dispatch("trial",{"source":"Ref($close,-1)"},str(i)), response)
            with self.assertRaises(CandidateError):
                run.dispatch("trial", {"source":"$close"}, "extra")
            self.assertNotIn("test", run.session.partitions)
            run.dispatch("submit_final", {"source":"$close"},"last")
            with self.assertRaises(CandidateError):
                run.dispatch("submit_final", {"source":"$volume"},"another")
            result=run.finish("completed")
            self.assertEqual(result["status"],"scored")
            self.assertEqual(result["trial_count"],5)

    def test_factor_eligibility_is_recomputed_on_hidden_labels(self):
        task = sample("factor")
        cutoff = task.test[0].isoformat()

        class VolumeSkill(TestSkill):
            def fetch(self, name, args):
                rows = super().fetch(name, args)
                for row in rows:
                    if "volume" in row and row["date"] < cutoff:
                        row["volume"] += task.universe.index(args["symbol"])
                return rows

        self.assertEqual(task.evaluator_version, "factor-coverage-3-hfq")
        self.assertEqual(task.model_copy(update={"adjustment": "none"}).evaluator_version,
                         "factor-coverage-3-raw")
        for direct in (False, True):
            with self.subTest(direct=direct), tempfile.TemporaryDirectory() as tmp:
                run = Run(task, VolumeSkill(), tmp)
                submission = {"source": "$volume"}
                if not direct:
                    tied = run.dispatch("trial", {"source": "$close * 0"}, "tied")
                    self.assertEqual(tied["status"], "ok")
                    self.assertEqual(tied["metrics"]["eligibility"], "ineligible")
                    answer = run.dispatch("trial", submission, "volume")
                    self.assertEqual(answer["candidate"], 2)
                    self.assertEqual(answer["metrics"]["eligibility"], "eligible")
                    submission = {"candidate": answer["candidate"]}
                self.assertEqual(run.dispatch("submit_final", submission, "final"), {"status": "frozen"})
                self.assertNotIn("test", run.session.partitions)
                result = run.finish("completed")
                self.assertEqual(result, json.loads((run.report.path / "result.json").read_text()))
                self.assertEqual(result["trial_count"], 0 if direct else 2)
                self.assertEqual(result["status"], "scored")
                metrics = result["metrics"]
                self.assertEqual(metrics["eligibility"], "ineligible")
                self.assertEqual(metrics["pairs"], metrics["eligible_pairs"])
                self.assertGreater(metrics["eligible_days"], 0)
                self.assertEqual(metrics["valid_days"], 0)
                self.assertIsNone(metrics["rank_ic"])

    def test_frozen_usage_preserves_zero_and_unknown(self):
        for tokens, source in [(0, "mcp_client"), (None, None)]:
            with self.subTest(tokens=tokens), tempfile.TemporaryDirectory() as tmp:
                run = Run(sample("factor"), TestSkill(), tmp)
                args = {"source": "$close"}
                run.dispatch("submit_final", args, "freeze", client_tokens=tokens)
                run.dispatch("submit_final", args, "freeze", client_tokens=20)
                with patch("quant_bench.runner.evaluate", return_value={}):
                    result = run.finish("completed")
                self.assertEqual((result["usage"], result["usage_source"]), (tokens, source))

    def test_usage_summary_keeps_sources_and_missing_counts_separate(self):
        reports = [
            {"usage_source": "mcp_client", "usage": 0},
            {"usage_source": "mcp_client", "usage": 50},
            {"usage_source": "dataelf_pi", "usage": 300},
            {"usage_source": "caller", "usage": 7},
            {"usage": 1000},
            {"usage": None, "usage_source": None},
            {"status": "infrastructure_failure"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "in-progress").mkdir()
            for index, result in enumerate(reports):
                path = root / str(index)
                path.mkdir()
                (path / "result.json").write_text(json.dumps(result))
            self.assertEqual(summarize_usage(root), {
                "runs_with_result": 7,
                "usage_by_source": {
                    "mcp_client": {"runs": 2, "total_tokens": 50, "mean_tokens": 25},
                    "dataelf_pi": {"runs": 1, "total_tokens": 300, "mean_tokens": 300},
                    "caller": {"runs": 1, "total_tokens": 7, "mean_tokens": 7},
                },
                "runs_without_usage": 2,
                "runs_with_unattributed_usage": 1,
            })

    def test_source_failure_does_not_consume_trial(self):
        with tempfile.TemporaryDirectory() as root:
            run = Run(sample("factor"),TestSkill(),root)
            with patch.object(run.session.skill,"fetch",side_effect=DataUnavailable("offline")):
                with self.assertRaises(DataUnavailable):
                    run.dispatch("trial",{"source":"$close"},"first")
            answer = run.dispatch("trial",{"source":"$close"},"first")
            self.assertEqual(answer["candidate"],1)
            self.assertEqual(run.finish("completed")["status"],"no_submission")

    def test_unresolved_data_vs_missing_submission(self):
        for mode, expected in [("offline", "data_unavailable"), ("recovered", "no_submission"),
                               ("optional", "no_submission"), ("no_attempt", "no_submission")]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                task = Task.load(ROOT / 'tests/tasks/factor/cn_001_research.yaml')
                run = Run(task, TestSkill(), root)
                if mode in ("offline", "recovered"):
                    with patch.object(run.session.skill, 'fetch', side_effect=DataUnavailable('calendar offline')):
                        with self.assertRaises(DataUnavailable):
                            run.dispatch('trial', {'source':'$close'}, 'failed')
                    # An unrelated successful tool is not proof of data recovery.
                    with patch.dict(run.research_tools, search_papers=lambda query: {'results': []}):
                        run.dispatch('search_papers', {'query': 'value'}, 'list')
                    if mode == 'recovered':
                        run.dispatch('get_market_bars', dict(symbol=task.universe[0],start='2023-01-03',end='2023-01-05',columns=['close']), 'bars')
                elif mode == 'optional':
                    with patch.dict(run.research_tools, read_document=Mock(side_effect=DataUnavailable('PDF offline'))), self.assertRaises(DataUnavailable):
                        run.dispatch('read_document', {'result_id':'doc'}, 'pdf')
                result = run.finish('completed')
                self.assertEqual((result['status'],result['submitted'],result['scoring_status']), (expected,False,'not_started'))
                if mode == 'offline':
                    self.assertEqual((result['failure_tool'],result['failure_call'],result['failure_stage']), ('trial',1,'validation'))

    def test_freeze_survives_hidden_data_failure_without_rescoring(self):
        for kind in ('factor','portfolio','prediction'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
                run = Run(sample(kind), TestSkill(), root)
                if kind == 'prediction':
                    run.research.image = 'test-image'
                    def snapshot(_, path, required):
                        self.assertEqual(required, ("predict.py",))
                        (path / 'predict.py').write_text('# frozen')
                        return 'test-digest'
                    with patch.object(run.research,'snapshot',side_effect=snapshot), patch('quant_bench.runner.score_bundle',return_value={}):
                        run.dispatch('trial',{'bundle_dir':'candidate'},'trial')
                    args, scorer = {'candidate':1}, 'quant_bench.runner.score_bundle'
                else:
                    args, scorer = {'source':'$close'}, 'quant_bench.runner.evaluate'
                run.dispatch('submit_final',args,'freeze')
                artifact = run.report.path/'submissions/final.json'
                before = artifact.read_bytes()
                with patch(scorer,side_effect=DataUnavailable('hidden calendar offline')) as score:
                    result = run.finish('completed')
                    self.assertIs(run.finish('completed'),result)
                    score.assert_called_once()
                self.assertEqual((result['status'],result['submitted'],result['scoring_status'],result['failure_stage']),
                                 ('data_unavailable',True,'failed','hidden_scoring'))
                self.assertEqual(run.report.path/result['final'],artifact)
                self.assertEqual(artifact.read_bytes(),before)
                self.assertEqual(json.loads((run.report.path/'result.json').read_text()),result)
                self.assertNotIn('metrics',result)
                if kind == 'prediction':
                    self.assertEqual((run.report.path/result['bundle']/'predict.py').read_text(),'# frozen')
                    self.assertEqual((result['candidate'],result['sha256'],result['image']), (1,'test-digest','test-image'))

    def test_visibility_and_full_table(self):
        task=sample("factor")
        run = Run(task, TestSkill(), self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(run.close)
        data = run.gateway
        for symbol, end in [(task.universe[0],"2024-01-02"),("sh999999","2023-05-15")]:
            with self.assertRaises(CandidateError):
                data.get_market_bars(symbol,"2023-01-01",end,columns=["close"])
        res=data.get_market_bars(task.universe[0],"2023-01-01","2023-06-01",columns=["close"])
        self.assertGreater(res["total_rows"],len(res["rows"]))
        self.assertEqual(data.compute_result(res["result_id"],"def compute(rows): return len(rows)")["value"],res["total_rows"])
        with self.assertRaises(CandidateError):
            data.compute_result("another-run","")

    def test_portfolio_session_defers_absent_open_to_execution(self):
        task = sample("portfolio")
        skill = TestSkill()
        fetch = skill.fetch

        def quotes(interface, args):
            rows = fetch(interface, args)
            if interface == "stock_zh_a_hist_sina" and args.get("adjust") in ("", "hfq"):
                if args["symbol"] == task.universe[-1]:
                    return []
                for row in rows:
                    row["open"] = None
            return rows

        with patch.object(skill, "fetch", side_effect=quotes):
            session = Session(task, skill, lambda *a, **kw: None)
            panel = session.partition("validation")
        self.assertTrue(pd.isna(panel.loc[task.universe[0]].iloc[0].open))
        self.assertTrue(panel.loc[task.universe[-1], "open"].isna().all())

    def test_revised_record_is_detected(self):
        data=Session(sample("factor"),TestSkill(),lambda *a,**kw:None)
        req={"symbol":"sh600000","start_date":"20230103","end_date":"20230103"}
        bars=data.fetch("stock_zh_a_hist_sina",req)
        bars[0]["volume"]+=1
        with patch.object(data.skill,"fetch",return_value=bars):
            with self.assertRaises(DataConflict):
                data.fetch("stock_zh_a_hist_sina",req)

    def test_rank_and_return_definitions(self):
        preds=pd.DataFrame([[1,2,3],[3,2,1]])
        metrics=rank_metrics(preds,pd.DataFrame([[1,2,3],[1,2,3]]))
        self.assertAlmostEqual(metrics["rank_ic"],0)
        m=performance([100,105,99],[.1,.2])
        self.assertAlmostEqual(m["mdd"],1-99/105)
        self.assertAlmostEqual(m["arr"],.99**126-1)

    def test_portfolio_strategy(self):
        task = sample("portfolio")
        data = Session(task, TestSkill(), lambda *a, **kw: None)
        metrics = evaluate(task, data, "def weights(state): return {s:0.1 for s in state['weights']}", "validation")
        self.assertIn("mdd", metrics)

    def test_candidate_execution_isolation(self):
        with Worker("def predict(x): return open('/etc/hostname').read()") as worker:
            with self.assertRaises(CandidateError):
                worker.call("predict",[])

    def test_no_future_and_constraints(self):
        task=sample("portfolio")
        session=Session(task,TestSkill(),lambda *a,**kw:None)
        with self.assertRaises(CandidateError):
            formula("Ref($close, -1)",session.partition("train"))
        with self.assertRaises(CandidateError):
            evaluate(task,session,"def weights(s):return {k:1 for k in s['weights']}","validation")
