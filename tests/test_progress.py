import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout, redirect_stderr
from unittest.mock import AsyncMock, Mock, patch

from quant_bench import cli
from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.progress import TerminalProgress
from test_benchmark import ROOT


class ProgressTests(unittest.TestCase):
    def test_color_and_heartbeat(self):
        class TTY(io.StringIO):
            def isatty(self):
                return True

        for stream, env, color in [(TTY(), {"TERM": "xterm"}, True), (TTY(), {"NO_COLOR": ""}, False),
                                   (TTY(), {"TERM": "dumb"}, False), (io.StringIO(), {}, False)]:
            with self.subTest(env=env, color=color), patch.dict(os.environ, env, clear=True):
                now = [0]
                with TerminalProgress(stream, clock=lambda: now[0]) as progress:
                    progress("partition", period="train")
                    now[0] = 15
                    progress._tick()
                    progress("finished", status="data_unavailable")
                    now[0] = 32
                    progress._tick()
                text = stream.getvalue()
                self.assertEqual("\033[" in text, color)
                self.assertEqual(text.count("本阶段已用 15 秒"), 1)
                self.assertIn("数据不可用", text.splitlines()[-1])
                self.assertFalse(progress.thread.is_alive())

    def invoke(self, task, agent=None, *, data_error=False, binary=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            argv = ["quant-bench", "run", str(ROOT / "tasks" / task), "--runs-dir", str(Path(root) / "runs")]
            if binary:
                argv.extend(["--dataelf", binary])
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(redirect_stdout(stdout))
            stack.enter_context(redirect_stderr(stderr))
            stack.enter_context(patch("quant_bench.data.session.Session.partition",
                                      side_effect=DataUnavailable("PRIVATE-DATA") if data_error else None))
            stack.enter_context(patch("quant_bench.evaluation.alpha158.vwap"))
            stack.enter_context(patch("quant_bench.research.runtime.Research.resolve_image"))
            if agent:
                stack.enter_context(patch.object(cli, "execute", side_effect=agent))
            status = 0
            try:
                cli.main()
            except SystemExit as exc:
                status = exc.code
            run_path, result = stdout.getvalue().splitlines()
            self.assertEqual(json.loads(result), json.loads((Path(run_path)/"result.json").read_text()))
            log, = (Path(root) / "logs").glob("*.log")
            self.assertEqual(log.stem, Path(run_path).name)
            self.assertRegex(log.stem, rf"^{task.split('/')[0]}_[0-9a-f]{{32}}$")
            self.assertEqual(log.stat().st_mode & 0o777, 0o600)
            text = log.read_text()
            self.assertIn("[初始化] 运行日志：", text)
            self.assertIn(stderr.getvalue().splitlines()[-1], text.splitlines()[-1])
            self.assertNotIn("\033[", text)
            self.assertNotIn("PRIVATE-OUTPUT", text)
            self.assertNotIn("PRIVATE-LOG", text)
            self.assertNotIn("PRIVATE-DATA", text)
            events = [json.loads(line)["event"] for line in (Path(run_path)/"events.jsonl").read_text().splitlines()]
        self.assertNotIn("PRIVATE", stderr.getvalue())
        self.assertNotIn("\033[", stderr.getvalue())
        return status, json.loads(result), stderr.getvalue(), events

    def test_alpha158_success_and_replay(self):
        def agent(run, *_):
            run.report.notify("started")
            run.research.image = "test-image"
            log = run.report.path.parent.parent / "logs" / (run.report.path.name + ".log")
            self.assertIn("[环境检查]", log.read_text())
            source = "# PRIVATE-CODE\nprint('训练')"
            def before_start():
                text = log.read_text()
                self.assertIn("[工具] call=1 run_python\n# --- run_python | call=1 ---\n" + source, text)
                self.assertNotIn("[完成]", text)
            with patch.object(run.research, "start", side_effect=before_start), patch(
                "quant_bench.research.runtime.capture", return_value=(0, b"PRIVATE-OUTPUT", False)
            ):
                for _ in range(2):
                    run.dispatch("run_python", {"source": source}, "python")
            self.assertEqual(log.read_text().count(source), 1)
            self.assertNotIn(source, (run.report.path / "events.jsonl").read_text())
            with patch.object(run.research, "snapshot", side_effect=CandidateError("PRIVATE")):
                with self.assertRaises(CandidateError):
                    run.dispatch("trial", {"bundle_dir": "PRIVATE"}, "bad")
            with patch.object(run.research, "snapshot", return_value="PRIVATE-DIGEST"):
                args = {"bundle_dir": "PRIVATE"}
                run.dispatch("trial", args, "one")
                run.dispatch("trial", args, "one")
                run.dispatch("submit_final", {"candidate": 1}, "final")
                run.dispatch("submit_final", {"candidate": 1}, "final")
            return "completed", None

        with patch("quant_bench.runner.score_bundle", return_value={"mse": 0.1}) as score:
            status, _, text, events = self.invoke("prediction/alpha158_cn_001.yaml", agent)
        self.assertEqual(status, 0)
        self.assertEqual([c.args[4] for c in score.call_args_list], ["validation", "test"])
        order = ["训练期", "验证期", "测试期", "[环境检查]", "DataElf 已启动", "准备训练表", "运行研究代码", "工具未成功",
                 "正在验证候选 1", "候选 1 已评分，剩余 4 次", "[已冻结]", "[隐藏评分]", "[完成]"]
        self.assertEqual(sorted(text.index(s) for s in order), [text.index(s) for s in order])
        for marker in ("正在验证候选", "[已冻结]", "[隐藏评分]"):
            self.assertEqual(text.count(marker), 1)
        self.assertNotIn("validating", events)
        self.assertNotIn("finished", events)

    def test_live_failure_details(self):
        def agent(run, *_):
            log = run.report.path.parent.parent / "logs" / (run.report.path.name + ".log")
            def unavailable(**kwargs):
                try:
                    raise OSError("PRIVATE-upstream detail")
                except OSError as exc:
                    raise DataUnavailable("AKTools calendar_trade_date_hist_sina unavailable (OSError)") from exc
            with patch.object(run.session, "query", side_effect=unavailable), self.assertRaises(DataUnavailable):
                run.dispatch("get_data", {}, "upstream")
            text = log.read_text()
            self.assertIn("call=1 get_data [data_unavailable] AKTools calendar_trade_date_hist_sina unavailable (OSError)", text)
            self.assertIn("Traceback (most recent call last)", text)
            self.assertIn("OSError: PRIVATE-upstream detail", text)
            with patch.object(run.research, "start"), patch("quant_bench.research.runtime.capture",
                    return_value=(1, b"ValueError: PRIVATE-child failure", True)):
                for _ in range(2):
                    run.dispatch("run_python", {"source": "pass"}, "child")
            with self.assertRaises(CandidateError):
                run.dispatch("describe_interface", {"interface": "foo"}, "invalid")
            text = log.read_text()
            self.assertIn("call=2 run_python [execution_error] Python 进程退出码 1", text)
            self.assertEqual(text.count("ValueError: PRIVATE-child failure"), 1)
            self.assertIn("[Python 输出已截断]", text)
            self.assertIn("call=4 describe_interface [request_error] unknown interface", text)
            self.assertNotIn("PRIVATE", (run.report.path / "events.jsonl").read_text())
            return "completed", None
        status, _, text, _ = self.invoke("prediction/cn_001.yaml", agent)
        self.assertEqual(status, 1)
        self.assertIn("call=1 get_data [data_unavailable]", text)
        self.assertNotIn("Traceback (most recent call last)", text)

    def test_aktools_proxy_is_local_to_child(self):
        from quant_bench.data.akshare_skill import aktools_env

        parent = {"http_proxy": "http://shell.invalid:1234", "HTTPS_PROXY": "http://shell.invalid:1234",
                  "NO_PROXY": "localhost"}
        config = {"http_proxy": "http://child.invalid:3128", "https_proxy": "http://child.invalid:3128",
                  "no_proxy": "127.0.0.1,.internal"}
        with tempfile.TemporaryDirectory() as prefix, patch.object(sys, "prefix", prefix), patch.dict(os.environ, parent, clear=True):
            inherited = aktools_env()
            self.assertEqual({k: v for k, v in inherited.items() if 'proxy' in k.lower()}, parent)
            path = Path(prefix) / "etc/quant-bench/aktools-proxy.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(config))
            env = aktools_env()
            for key, value in config.items():
                self.assertEqual((env[key], env[key.upper()]), (value, value))
            self.assertEqual(dict(os.environ), parent)
            path.write_text('{}')
            with self.assertRaises(ValueError):
                aktools_env()

    def test_aktools_error_body_private_and_live(self):
        from mcp.types import CallToolResult, TextContent

        def reply(error, *parts):
            return CallToolResult(isError=error, content=[TextContent(type="text", text=s) for s in parts])

        def agent(run, *_):
            page = json.dumps({"total_rows": 2, "offset": 0, "rows": [{"data": "PRIVATE-success-row"}]})
            client = Mock(initialize=AsyncMock(), call_tool=AsyncMock(side_effect=[reply(False, page),
                          reply(True, "ProxyError: PRIVATE-proxy timeout", "line two"), reply(True)]))
            with patch("quant_bench.data.akshare_skill.stdio_client", return_value=nullcontext((None, None))), patch(
                    "quant_bench.data.akshare_skill.ClientSession", return_value=nullcontext(client)), patch(
                    "quant_bench.data.akshare_skill.TemporaryDirectory", return_value=nullcontext(".")):
                for _ in range(2):
                    with self.assertRaises(DataUnavailable) as caught:
                        run.session.fetch("calendar_trade_date_hist_sina", {})
                    self.assertNotIn("PRIVATE", str(caught.exception))
            log = run.report.path.parent.parent / "logs" / (run.report.path.name + ".log")
            text = log.read_text()
            self.assertIn("[AKTools 错误原文] calendar_trade_date_hist_sina offset=1\nProxyError: PRIVATE-proxy timeout\nline two", text)
            self.assertIn("offset=0\n（MCP 未返回文本）", text)
            self.assertNotIn("PRIVATE-success-row", text)
            self.assertNotIn("PRIVATE", (run.report.path / "events.jsonl").read_text())
            return "completed", None

        status, result, _, _ = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual(status, 1)
        self.assertNotIn("PRIVATE", json.dumps(result))

    def test_factor_invalid_then_direct_submit(self):
        def agent(run, *_):
            run.dispatch("trial", {"source": ""}, "invalid")
            run.dispatch("submit_final", {"source": "$close"}, "freeze")
            return "completed", None
        with patch("quant_bench.runner.evaluate", return_value={}):
            status, _, text, _ = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual(status, 0)
        self.assertIn("候选 1 无效，剩余 4 次", text)
        self.assertIn("[已冻结]", text)
        self.assertIn("[隐藏评分]", text)
        for marker in ("正在验证候选", "[环境检查]", "[数据准备]"):
            self.assertNotIn(marker, text)

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/shm").is_dir(), "DataElf wrapper requires Linux tmpfs")
    def test_real_exit_one_without_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp)/"fake-dataelf"
            binary.write_text("#!/bin/sh\nprintf 'PRIVATE-LOG PI_PRIVATE\\n' >&2\nexit 1\n")
            binary.chmod(0o700)
            status, result, text, _ = self.invoke("prediction/alpha158_cn_001.yaml", binary=str(binary))
        self.assertEqual((status, result["status"], result["trial_count"]), (1, "agent_exit_1", 0))
        self.assertIn("DataElf 已启动", text)
        self.assertIn("DataElf 退出码 1", text)
        self.assertIn("未记录更具体的原因", text)
        self.assertNotIn("[隐藏评分]", text)

    def test_hidden_failure_reports_frozen_answer(self):
        def agent(run, *_):
            run.dispatch("submit_final", {"source":"$close"}, "final")
            return "completed", 0
        with patch("quant_bench.runner.evaluate", side_effect=RuntimeError("PRIVATE-engine")):
            status, result, text, events = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual((status, result["status"], result["submitted"], result["scoring_status"]),
                         (1, "infrastructure_failure", True, "failed"))
        self.assertEqual(result["failure_stage"], "hidden_scoring")
        self.assertIn("已提交，冻结答案已保留", text)
        self.assertNotIn("PRIVATE", json.dumps(result)); self.assertIn("scoring_error", events)

    def test_preflight_failure_does_not_launch(self):
        status, result, text, _ = self.invoke("prediction/alpha158_cn_001.yaml", data_error=True)
        self.assertEqual((status, result["status"]), (1, "data_unavailable"))
        self.assertIn("训练期", text)
        self.assertEqual(result["failure_stage"], "preflight")
        self.assertFalse(result["submitted"])
        self.assertEqual(result["scoring_status"], "not_started")
        self.assertIn("[失败] 数据准备", text)
        self.assertNotIn("[Agent]", text)
        self.assertNotIn("[隐藏评分]", text)
