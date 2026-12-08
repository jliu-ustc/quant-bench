"""Opt-in conformance test: three real harnesses, one deterministic local provider."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

import yaml
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

from test_benchmark import ROOT, public_tools
from test_factor_library import SOURCE, SignalSkill
from quant_bench.factor_library import FactorLibrary
from quant_bench.contracts import Task


def event(name, **body):
    return f"event: {name}\ndata: " + json.dumps({"type": name, **body}) + "\n\n"


def messages_reply(call, index):
    usage = {"input_tokens": 20, "output_tokens": 5}
    message = {"id": f"m{index}", "type": "message", "role": "assistant", "content": [],
               "model": "deepseek-v4-flash", "usage": usage, "stop_reason": None}
    text = event("message_start", message=message)
    if call:
        name, args = call
        block = {"type":"tool_use","id":f"call{index}", "name":name, "input":{}}
        delta = {"type":"input_json_delta","partial_json":json.dumps(args)}
    else:
        block, delta = {"type":"text","text":""}, {"type":"text_delta","text":"Smoke complete."}
    return (text + event("content_block_start", index=0, content_block=block)
            + event("content_block_delta", index=0, delta=delta) + event("content_block_stop", index=0)
            + event("message_delta", delta={"stop_reason":"tool_use" if call else "end_turn","stop_sequence":None},
                    usage=usage) + event("message_stop"))


def chat_reply(call, index):
    def chunk(delta, reason=None):
        data = {"id":f"chat-{index}","model":"bench-smoke","created":1,"object":"chat.completion.chunk",
                "choices":[{"index":0,"delta":delta,"finish_reason":reason}]}
        return "data: " + json.dumps(data) + "\n\n"
    delta = {"role":"assistant", "content":"" if call else "Smoke complete."}
    if call:
        name, args = call
        delta["tool_calls"] = [{"index":0,"id":f"call{index}","type":"function",
                                "function":{"name":name, "arguments":json.dumps(args)}}]
    return chunk(delta) + chunk({}, "tool_calls" if call else "stop") + "data: [DONE]\n\n"


class LauncherTests(unittest.TestCase):
    def test_script_uses_project_config_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "print-args"
            executable.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            executable.chmod(0o700)
            env = dict(os.environ, QUANT_BENCH_BIN=str(executable), QUANT_BENCH_CONFIG="")
            args = subprocess.check_output([str(ROOT / "run.sh"), "deepseekharness"],
                                           cwd=tmp, env=env, text=True).splitlines()
            self.assertEqual(args, ["run", "--config", str(ROOT.resolve() / "run.yaml"), "deepseekharness"])

    def test_default_explicit_and_legacy_task(self):
        from quant_bench import cli
        old = ROOT/"tests/tasks/portfolio/cn_001.yaml"
        for args, env, name, task in [([], "", "dataelf", None), ([], "pi", "pi", None),
                                       (["dataelf"], "pi", "dataelf", None),
                                       ([str(old)], "pi", "pi", old),
                                       (["deepseekharness", "--task", str(old)], "", "deepseekharness", old)]:
            with self.subTest(args=args, env=env), patch.object(cli, "_run") as invoke, \
                    patch.dict(os.environ, {"QUANT_BENCH_AGENT":env, "QUANT_BENCH_TASK":""}), \
                    patch.object(sys, "argv", ["quant-bench", "run", *args]), redirect_stderr(StringIO()):
                cli.main()
                parsed = invoke.call_args.args[0]
                self.assertEqual(parsed.agent, name)
                self.assertEqual(parsed.task, task or ROOT/"examples/factor/cn_daily_001.yaml")

    def test_configured_task_yields_to_explicit_and_legacy_paths(self):
        from quant_bench import cli
        default = Path("default task.yaml")
        other = Path("other task.yml")
        for args, expected in [(["pi"], default), (["pi", "--task", str(other)], other), ([str(other)], other)]:
            with self.subTest(args=args), patch.dict(os.environ, {"QUANT_BENCH_TASK":str(default)}), \
                    patch.object(cli, "_run") as launch, patch.object(sys, "argv", ["quant-bench", "run", *args]), \
                    redirect_stderr(StringIO()):
                cli.main()
                self.assertEqual(launch.call_args.args[0].task, expected)


@unittest.skipUnless(os.environ.get("QUANT_BENCH_HARNESS_TESTS") == "1", "requires the selected native harnesses")
class NativeHarnessTests(unittest.TestCase):
    def test_same_tools_validation_freeze_and_hidden_scores(self):
        task = Task.load(ROOT/"tests/tasks/factor/cn_001_library_smoke.yaml")
        library = Path(self.enterContext(tempfile.TemporaryDirectory(dir="/dev/shm")))
        expected = set(public_tools(task))
        baseline = None
        agents = os.environ.get("QUANT_BENCH_TEST_AGENTS", "dataelf,pi,deepseekharness").split(",")
        for name in agents:
            for direct in (False, True):
                with self.subTest(harness=name, direct=direct):
                    result, feedback = self.run_harness(name, direct, task, expected, library)
                    if baseline is None:
                        baseline = result["metrics"], result["sha256"], result["library_version"], feedback
                    self.assertEqual((result["metrics"], result["sha256"], result["library_version"]), baseline[:3])
                    if not direct and baseline[3] is not None:
                        self.assertEqual(feedback, baseline[3])

        store = FactorLibrary(library)
        receipt = store.publish("harness-smoke", SignalSkill())
        self.assertEqual(len(receipt["decisions"]), 2 * len(agents))
        self.assertEqual(sum(v["status"] == "added" for v in receipt["decisions"].values()), 1)
        self.assertEqual(store.publish("harness-smoke", SignalSkill()), receipt)

    def run_harness(self, name, direct, task, expected, library):
        requests = []
        calls = [("list_reference_factors", {"limit":1}), ("get_market_bars", {
            "symbol":task.universe[0], "start":str(task.train[0]), "end":str(task.train[1]), "columns":["close"]})]
        if not direct:
            calls.append(("trial", {"source": SOURCE}))
        calls.append(("submit_final", {"source":SOURCE} if direct else {"candidate":1}))

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                models = [{"id":"deepseek-v4-flash","object":"model","max_model_len":999999}]
                if direct and self.headers.get("Authorization") == "Bearer test-credential-748":
                    models.append({"id":"bench-smoke","max_model_len":65536})
                body = json.dumps({"data":models}).encode()
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if "test-credential-748" not in (self.headers.get("Authorization", "") + self.headers.get("x-api-key", "")):
                    self.send_error(401)
                    return
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                ix = len(requests)
                requests.append(payload)
                if ix > len(calls):
                    self.send_error(400)
                    return
                call = calls[ix] if ix < len(calls) else None
                if self.path.endswith("/messages"):
                    call = ("mcp__bench__"+call[0],call[1]) if call else None
                    body = messages_reply(call,ix)
                else:
                    body = chat_reply(call,ix)
                raw = body.encode()
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp, ThreadingHTTPServer(("127.0.0.1",0), Provider) as provider:
            root = Path(tmp)
            thread = threading.Thread(target=provider.serve_forever,daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{provider.server_port}"
            profile = root/"profile"
            profile.mkdir()
            profile.joinpath("models.json").write_text(json.dumps({"providers":{"bench":{
                "baseUrl": url+"/v1","api":"openai-completions","apiKey":"test-credential-748",
                "models":[{"id":"bench-smoke","name":"Smoke","contextWindow":128000,"maxTokens":4096}]}}}))
            env = dict(os.environ, PI_CODING_AGENT_DIR=str(profile), DATAELF_PI_MODEL="bench/bench-smoke",
                       QUANT_BENCH_PI_MODEL="bench/bench-smoke", DEEPSEEK_BASE_URL=url,
                       DEEPSEEK_API_KEY="test-credential-748", QUANT_BENCH_DSH_MODEL="deepseek-v4-flash",
                       NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1", PI_OFFLINE="1")
            if name == "dataelf" and os.getenv("PI_CODING_AGENT_DIR"):
                (root/"npm").symlink_to(Path(os.environ["PI_CODING_AGENT_DIR"]).resolve().parent/"npm")
            # Inject the deterministic market fixture only into the installed CLI.
            # Native harnesses, MCP helpers and the production package remain unmodified.
            fixtures = root/"fixtures"
            fixtures.mkdir()
            fixtures.joinpath("sitecustomize.py").write_text(
                "import sys\nfrom pathlib import Path\n"
                "if Path(sys.argv[0]).name == 'quant-bench':\n"
                f"    sys.path.insert(0, {str(ROOT/'tests')!r})\n"
                "    from test_factor_library import SignalSkill\n"
                "    from quant_bench import cli\n"
                "    from contextlib import nullcontext\n"
                "    cli.MarketDataPool = lambda **kwargs: nullcontext(SignalSkill())\n")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(fixtures), env.get("PYTHONPATH")]))
            binary = Path(sys.executable).with_name("quant-bench")
            env["QUANT_BENCH_BIN"] = str(binary)
            smoke_task = str(ROOT/"tests/tasks/factor/cn_001_library_smoke.yaml")
            launcher = [str(binary), "run", "--task", smoke_task]
            if direct:
                for variable in ("DATAELF_PI_MODEL", "QUANT_BENCH_PI_MODEL", "DEEPSEEK_API_KEY",
                                 "DEEPSEEK_BASE_URL", "QUANT_BENCH_DSH_MODEL", "QUANT_BENCH_MODEL"):
                    env.pop(variable, None)
                model = "deepseek-v4-flash" if name == "deepseekharness" else "bench/bench-smoke"
                endpoint = url if name == "deepseekharness" else url + "/v1"
                cfg = {"harness": name, "task": smoke_task,
                       "runs_dir": str(root/"runs"), "harnesses": {name: {
                           "model": model, "base_url": endpoint, "api_key": "test-credential-748"}}}
                if name != "deepseekharness":
                    cfg["harnesses"][name]["max_tokens"] = 8192
                    cfg["harnesses"][name]["context_window"] = 1048576
                    # Verify the gateway in YAML supplies both the endpoint and the key.
                    profile.joinpath("models.json").unlink()
                config = root / "test run.yaml"
                config.write_text(yaml.safe_dump(cfg))
                launcher = [str(ROOT/"run.sh"), "--config", str(config)]
            try:
                proc = subprocess.run([*launcher,name,"--online","--runs-dir",str(root/"runs"),
                                       "--library-dir",str(library),"--factor-batch","harness-smoke"], cwd=ROOT,
                                      env=env, capture_output=True, text=True, timeout=165)
            finally:
                provider.shutdown()
                thread.join()
            logs = list((root/"logs").glob("*.log"))
            log = logs[0].read_text() if logs else ""
            self.assertEqual(proc.returncode, 0, f"{proc.stderr[-1800:]}\n{log[-1100:]}\nprovider calls={len(requests)}")
            self.assertIn("评测结果", proc.stdout)
            self.assertIn("RankIC", proc.stdout)
            for label in ("运行信息", "隐藏回测", "参考因子", "╭", "╯"):
                self.assertIn(label, proc.stdout)
            self.assertIn("INFO [入库评估]", proc.stderr)
            self.assertNotIn('{"evaluator":', proc.stdout)
            paths = list((root/"runs").glob("*/result.json"))
            self.assertEqual(len(paths), 1)
            result = json.loads(paths[0].read_text())
            self.assertEqual((result["harness"],result["status"],result["trial_count"]),(name,"scored",int(not direct)))
            self.assertEqual(len(requests),len(calls)+1)
            if name != "deepseekharness":
                limits = {r.get("max_completion_tokens", r.get("max_tokens")) for r in requests}
                self.assertEqual(limits, {8192 if direct else 4096})
            tools = requests[0]["tools"]
            presented = {t.get("function",t)["name"].removeprefix("mcp__bench__") for t in tools}
            self.assertEqual(presented,expected)
            private_dates = [str(d) for d in [*task.test,*task.admission]]
            self.assertFalse(any(d in json.dumps(requests[0]) for d in private_dates))
            self.assertNotIn("test-credential-748",log)
            self.assertIn("Smoke complete.", log)
            trace = [json.loads(line) for line in paths[0].with_name("events.jsonl").read_text().splitlines()]
            if name == "pi":
                limits = [e for e in trace if e["event"] == "pi_request_budget"]
                self.assertEqual(len(limits), len(requests))
                self.assertEqual([e["request_limit"] for e in limits],
                                 [r.get("max_completion_tokens",r.get("max_tokens")) for r in requests])
                window = 65536 if direct else 128000
                selection = [e for e in trace if e["event"] == "pi_context_window"]
                self.assertEqual([(e["source"], e["context_window"]) for e in selection],
                                 [("api" if direct else "fallback", window)])
                self.assertTrue(all(e["context_window"] == window for e in limits))
                replies = [e for e in trace if e["event"] == "pi_response_usage"]
                self.assertEqual(len(replies), len(requests))
            self.assertEqual([e["tool"] for e in trace if e["event"]=="tool_call"],[n for n,_ in calls])
            if not direct:
                self.assertIn("library_similarity",json.dumps(requests[-2]))
                return result, next(e["metrics"] for e in trace if e["event"] == "trial")
            return result,None
