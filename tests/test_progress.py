import asyncio
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout, redirect_stderr
from unittest.mock import AsyncMock, Mock, patch

from quant_bench import cli
from quant_bench.report import Report
from quant_bench.agent.dataelf import forward_dialogue
from quant_bench.contracts import CandidateError, DataUnavailable
from quant_bench.progress import TerminalProgress, print_score_table
from test_benchmark import ROOT, sample


class ProgressTests(unittest.TestCase):
    def test_score_table_centered_at_terminal_width(self):
        result = {"task_id": "short", "evaluator": "factor-library-1.1-hfq", "trial_count": 1,
                  "seconds": 1., "metrics": {"rank_ic": .2}}
        for width in (48, 120):
            stream = io.StringIO()
            with patch.dict(os.environ, {"COLUMNS": str(width)}):
                print_score_table(result, stream)
            border = next(line for line in stream.getvalue().splitlines() if "╭" in line)
            left = border.index("╭")
            right = width - border.index("╮") - 1
            self.assertLessEqual(abs(left - right), 1)
            self.assertGreaterEqual(right, 0)
            if width == 120:
                self.assertGreater(left, 0)
            self.assertIn("RankIC", stream.getvalue())

    def test_prediction_table_shows_rank_target_and_basis_point_errors(self):
        result = {"task_id": "prediction", "evaluator": "prediction-rankic-1-hfq", "trial_count": 1,
                  "seconds": 1., "primary_metric": "rank_ic",
                  "metrics": {"mse": 0.000225, "mse_bps2": 22500, "rmse_bps": 150,
                              "rank_ic": None, "rank_icir": None, "valid_days": 0}}
        stream = io.StringIO()
        with patch.dict(os.environ, {"COLUMNS": "120"}):
            print_score_table(result, stream)
        text = stream.getvalue()
        self.assertLess(text.index("RankIC（主指标）"), text.index("MSE（bp²）"))
        self.assertIn("不可评估（有效排名日为 0）", text)
        self.assertIn("RMSE（bp）", text)
        self.assertNotIn("0.000225", text)
        self.assertIn("22500", text)
        self.assertIn("150", text)

    def test_table_explains_degenerate_factor_ir(self):
        for std, explanation in [(1e-14, "跨日波动近零"), (None, "有效日不足 2 天"), (.2, None)]:
            stream = io.StringIO()
            metrics = {"rank_icir": 0., "rank_ic_daily_std": std}
            print_score_table({"task_id": "smoke", "evaluator": "factor-library-1.1-hfq",
                               "trial_count": 1, "seconds": 1., "metrics": metrics}, stream)
            if explanation:
                self.assertIn(explanation, stream.getvalue())
            else:
                self.assertNotIn("跨日波动近零", stream.getvalue())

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
            argv = ["quant-bench", "run", str(ROOT / "tests/tasks" / task), "--runs-dir", str(Path(root) / "runs"), "--online"]
            if binary:
                argv.extend(["--dataelf", binary])
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(redirect_stdout(stdout))
            stack.enter_context(redirect_stderr(stderr))
            stack.enter_context(patch("quant_bench.data.session.Session.partition",
                                      side_effect=DataUnavailable("market service unavailable") if data_error else None))
            stack.enter_context(patch("quant_bench.evaluation.alpha158.vwap"))
            stack.enter_context(patch("quant_bench.research.runtime.Research.resolve_image"))
            if agent:
                stack.enter_context(patch.object(cli, "execute", side_effect=agent))
            status = 0
            try:
                cli.main()
            except SystemExit as exc:
                status = exc.code
            run_path, = (Path(root)/"runs").iterdir()
            result = json.loads((run_path/"result.json").read_text())
            self.assertIn(str(run_path.resolve()), stderr.getvalue())
            for line in stderr.getvalue().splitlines():
                self.assertRegex(line, r"^\[\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\] (INFO|WARNING|ERROR) \[[^]]+\] ")
            log, = (Path(root) / "logs").glob("*.log")
            if status == 0:
                self.assertIn("评测结果", stdout.getvalue())
                self.assertIn("╭", stdout.getvalue())
                self.assertIn("╯", stdout.getvalue())
                self.assertIn(result["task_id"], stdout.getvalue())
                self.assertNotIn('{"evaluator":', stdout.getvalue())
                locations = stdout.getvalue().split("文件位置", 1)[1]
                self.assertIn("运行日志", locations)
                self.assertIn("结果目录", locations)
                # Rich folds long paths across lines to fit the terminal.
                values = "".join(row.split("│")[-2].strip() for row in locations.splitlines() if "│" in row)
                self.assertEqual(values, str(log.resolve()) + str(run_path.resolve()))
            else:
                self.assertEqual(stdout.getvalue(), "")
            self.assertEqual(log.stem, Path(run_path).name)
            self.assertRegex(log.stem, rf"^{task.split('/')[0]}_[0-9]{{8}}_[0-9]{{6}}$")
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
        return status, result, stderr.getvalue(), events

    def test_existing_sibling_log_uses_next_second_without_overwrite(self):
        with tempfile.TemporaryDirectory() as root, TerminalProgress(io.StringIO()) as progress:
            root = Path(root)
            logs = root / "logs"
            logs.mkdir()
            old = logs / "factor_20261202_235959.log"
            old.write_text("previous run")
            start = time.mktime((2026, 12, 2, 23, 59, 59, 0, 0, -1))
            with patch("quant_bench.report.time", wraps=time) as clock:
                clock.time.side_effect = [start + .75, start + .75, start + 1]
                report = Report(root / "other-runs", sample("factor"), progress)
                clock.sleep.assert_called_once_with(.25)
            self.assertEqual(report.path.name, "factor_20261203_000000")
            self.assertEqual(report.log_path, logs / (report.path.name + ".log"))
            self.assertEqual(list(report.path.parent.iterdir()), [report.path])
            self.assertEqual(old.read_text(), "previous run")

    def test_private_dialogue_is_live_and_handles_partial_writes(self):
        def agent(run, *_):
            log = run.report.path.parent.parent / "logs" / (run.report.path.name + ".log")
            records = [
                {"kind": "system", "text": "PRIVATE-system"},
                {"kind": "tools", "text": "PRIVATE-schema"},
                {"kind": "user", "text": "PRIVATE-task\n训练期"},
                {"kind": "assistant", "text": "PRIVATE-reply"},
                {"kind": "call", "name": "get_market_bars", "id": "request-7", "text": '{"symbol":"PRIVATE-symbol"}'},
                {"kind": "result", "name": "get_market_bars", "id": "request-7", "text": "PRIVATE-行情"},
                {"kind": "error", "name": "get_market_bars", "id": "request-8", "text": "PRIVATE-invalid"},
            ]
            spool = run.report.path / "test-dialogue"
            with spool.open("wb") as writer, spool.open("rb") as reader:
                for record in records:
                    encoded = json.dumps(record, ensure_ascii=False).encode() + b"\n"
                    writer.write(encoded[:-3])
                    writer.flush()
                    forward_dialogue(reader, run.report)
                    self.assertNotIn(record["text"].splitlines()[0], log.read_text())
                    writer.write(encoded[-3:])
                    writer.flush()
                    forward_dialogue(reader, run.report)
                forward_dialogue(reader, run.report)
            text = log.read_text()
            self.assertIn("PRIVATE-task\n    训练期", text)
            self.assertIn("[工具参数] get_market_bars id=request-7", text)
            self.assertIn("[工具返回] get_market_bars id=request-7", text)
            self.assertIn("[工具错误] get_market_bars id=request-8", text)
            lines = [r["text"].splitlines()[0] for r in records]
            self.assertEqual(sorted(lines, key=text.index), lines)
            self.assertTrue(all(text.count(line) == 1 for line in lines))
            self.assertNotIn("PRIVATE", (run.report.path / "events.jsonl").read_text())
            return "completed", None

        self.invoke("factor/cn_001.yaml", agent)

    def test_alpha158_success_and_replay(self):
        def agent(run, *_):
            run.report.notify("started")
            run.research.image = "test-image"
            log = run.report.path.parent.parent / "logs" / (run.report.path.name + ".log")
            self.assertIn("[环境检查]", log.read_text())
            source = "# PRIVATE-CODE\nprint('训练')"
            def before_start():
                text = log.read_text()
                self.assertIn("DEBUG [接口] [工具] call=1 run_python", text)
                self.assertIn("DEBUG [研究] 执行 Python 源码\n# --- run_python | call=1 ---\n" + source, text)
                self.assertNotIn("[结果]", text)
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
                 "正在验证候选 1", "候选 1 已评分，剩余 4 次", "[提交] 已冻结", "[隐藏回测]", "[结果]"]
        self.assertEqual(sorted(text.index(s) for s in order), [text.index(s) for s in order])
        for marker in ("正在验证候选", "[提交] 已冻结", "[隐藏回测]"):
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
            with patch.dict(run.research_tools, get_market_bars=unavailable), self.assertRaises(DataUnavailable):
                run.dispatch("get_market_bars", {}, "upstream")
            text = log.read_text()
            self.assertIn("call=1 get_market_bars [data_unavailable] AKTools calendar_trade_date_hist_sina unavailable (OSError)", text)
            self.assertIn("Traceback (most recent call last)", text)
            self.assertIn("OSError: PRIVATE-upstream detail", text)
            with patch.object(run.research, "start"), patch("quant_bench.research.runtime.capture",
                    return_value=(1, b"ValueError: PRIVATE-child failure", True)):
                for _ in range(2):
                    run.dispatch("run_python", {"source": "pass"}, "child")
            with self.assertRaises(CandidateError):
                run.dispatch("aggregate_result", {"result_id":"foo", "column":"close", "operation":"count"}, "invalid")
            text = log.read_text()
            self.assertIn("call=2 run_python [execution_error] Python 进程退出码 1", text)
            self.assertEqual(text.count("ValueError: PRIVATE-child failure"), 1)
            self.assertIn("[Python 输出已截断]", text)
            self.assertIn("call=4 aggregate_result [request_error] unknown result or column", text)
            self.assertNotIn("PRIVATE", (run.report.path / "events.jsonl").read_text())
            return "completed", None
        status, _, text, _ = self.invoke("prediction/cn_001.yaml", agent)
        self.assertEqual(status, 1)
        self.assertIn("call=1 get_market_bars [data_unavailable]", text)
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

    def test_mcp_frozen_rejection_once_and_schema_failure_visible(self):
        from mcp import Client
        from quant_bench.research.gateway.mcp_server import build_server

        def agent(run, *_):
            callback = AsyncMock()
            async def calls():
                async with Client(build_server(run, on_freeze=callback)) as client:
                    self.assertTrue((await client.call_tool("submit_final", {})).is_error)
                    callback.assert_not_awaited()
                    self.assertFalse((await client.call_tool("submit_final", {"source": "$close"})).is_error)
                    callback.assert_awaited_once()
                    reply = await client.call_tool("summarize_market_bars", {"result_id": "unknown"})
                    self.assertTrue(reply.is_error)
                    self.assertEqual(reply.content[0].text, "Error executing tool summarize_market_bars: run closed")
                    self.assertTrue((await client.call_tool("get_market_bars", {"columns": []})).is_error)
            asyncio.run(calls())
            return "completed", None

        with patch("quant_bench.runner.evaluate", return_value={"rank_ic": 0.05}):
            status, _, text, _ = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual(status, 0)
        self.assertEqual(text.count("run closed"), 1)
        self.assertIn("WARNING [接口] 工具未成功：call=3 summarize_market_bars", text)
        self.assertIn("（最终提交已冻结）", text)
        self.assertIn("WARNING [接口] Tool 'get_market_bars' rejected arguments", text)
        self.assertIn("INFO [隐藏回测]", text)

    def test_factor_invalid_then_direct_submit(self):
        def agent(run, *_):
            run.dispatch("trial", {"source": ""}, "invalid")
            run.dispatch("submit_final", {"source": "$close"}, "freeze")
            return "completed", None
        with patch("quant_bench.runner.evaluate", return_value={}):
            status, _, text, _ = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual(status, 0)
        self.assertIn("候选 1 无效，剩余 4 次", text)
        self.assertIn("[提交] 已冻结", text)
        self.assertIn("[隐藏回测]", text)
        for marker in ("正在验证候选", "[环境检查]", "[数据准备]"):
            self.assertNotIn(marker, text)

    @unittest.skipUnless(sys.platform.startswith("linux") and Path("/dev/shm").is_dir(), "DataElf wrapper requires Linux tmpfs")
    def test_real_exit_one_without_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp)/"fake-dataelf"
            binary.write_text("#!/bin/sh\nprintf 'provider unavailable api_key=PRIVATE-LOG\\n' >&2\nexit 1\n")
            binary.chmod(0o700)
            status, result, text, _ = self.invoke("prediction/alpha158_cn_001.yaml", binary=str(binary))
        self.assertEqual((status, result["status"], result["trial_count"]), (1, "agent_exit_1", 0))
        self.assertIn("DataElf 已启动", text)
        self.assertIn("ERROR [Agent] DataElf 退出码 1", text)
        self.assertIn("provider unavailable api_key=[REDACTED]", text)
        self.assertEqual(result["error"], "provider unavailable api_key=[REDACTED]")
        self.assertNotIn("[隐藏回测]", text)

    def test_structured_harness_errors_and_silent_exit(self):
        from quant_bench.agent.failure import exit_reason
        from quant_bench.diagnostics import diagnostic_text
        dsh_error = {"type": "final", "reason": {"kind": "error", "error": {
            "code": "MISSING_CREDENTIAL", "message": "set DEEPSEEK_API_KEY"}}}
        self.assertEqual(exit_reason("deepseekharness", json.dumps(dsh_error), "", 1),
                         "MISSING_CREDENTIAL: set DEEPSEEK_API_KEY")
        pi_error = {"type": "message_end", "message": {"role": "assistant", "stopReason": "error",
                                                       "errorMessage": "provider HTTP 401"}}
        self.assertEqual(exit_reason("pi", json.dumps(pi_error), "", 1), "provider HTTP 401")
        self.assertIn("信号 9", exit_reason("pi", "", "", -9))
        self.assertIn("未输出错误详情", exit_reason("dataelf", "", "", 1))
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-secret-992"}):
            self.assertEqual(diagnostic_text("HTTP 401: Bearer test-secret-992"), "HTTP 401: Bearer [REDACTED]")

    def test_pi_length_limit_excludes_truncated_transcript(self):
        from quant_bench.agent.failure import terminal_reason
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "agent.log"
            msg = {"role": "assistant", "content": ["private" * 15000],
                   "stopReason": "length", "usage": {"output": 6144}}
            raw.write_text(json.dumps({"type": "message_end", "message": msg}) + "\n")
            reason = terminal_reason("pi", raw, "", 0)
            self.assertNotIn("单次输出达到", reason)
            self.assertIn("6144", reason)
            self.assertIn("finish_reason=length", reason)
            self.assertNotIn("private", reason)
            raw.write_text("private" * 15000)
            self.assertNotIn("private", terminal_reason("pi", raw, "", 1))

    def test_driver_failure_after_freeze_still_scores(self):
        def agent(run, *_):
            run.dispatch("submit_final", {"source": "$close"}, "freeze")
            raise RuntimeError("lost client")
        with patch("quant_bench.runner.evaluate", return_value={"rank_ic": .2}):
            status, result, _, _ = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual((status, result["submitted"], result["status"], result["agent"]),
                         (0, True, "scored", "agent_error"))

    def test_frozen_waiting_for_verifier_is_informational(self):
        stream = io.StringIO()
        with TerminalProgress(stream) as progress:
            progress("finished", status="frozen", submitted=True)
        self.assertIn("INFO [提交] 答案已冻结", stream.getvalue())
        self.assertNotIn("ERROR", stream.getvalue())

    def test_hidden_failure_reports_frozen_answer(self):
        def agent(run, *_):
            run.dispatch("submit_final", {"source":"$close"}, "final")
            return "completed", 0
        with patch("quant_bench.runner.evaluate", side_effect=RuntimeError("scoring engine disconnected")):
            status, result, text, events = self.invoke("factor/cn_001.yaml", agent)
        self.assertEqual((status, result["status"], result["submitted"], result["scoring_status"]),
                         (1, "infrastructure_failure", True, "failed"))
        self.assertEqual(result["failure_stage"], "hidden_scoring")
        self.assertIn("已提交，冻结答案已保留", text)
        self.assertIn("ERROR [隐藏回测] RuntimeError: scoring engine disconnected", text)
        self.assertIn("scoring_error", events)

    def test_preflight_failure_does_not_launch(self):
        status, result, text, _ = self.invoke("prediction/alpha158_cn_001.yaml", data_error=True)
        self.assertEqual((status, result["status"]), (1, "data_unavailable"))
        self.assertIn("训练期", text)
        self.assertEqual(result["failure_stage"], "preflight")
        self.assertFalse(result["submitted"])
        self.assertEqual(result["scoring_status"], "not_started")
        self.assertIn("ERROR [数据准备]", text)
        self.assertNotIn("[Agent]", text)
        self.assertNotIn("[隐藏回测]", text)
