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
    def test_single_and_matrix_use_the_harbor_launcher(self):
        from quant_bench import cli
        for extra, expected in [([],Path("run.yaml")), (["--config","my run.yaml"],Path("my run.yaml"))]:
            with self.subTest(extra=extra), patch("quant_bench.harbor.matrix.launch") as launch, patch.object(
                    sys, "argv", ["quant-bench","run",*extra]):
                cli.main()
                launch.assert_called_once_with(expected)


@unittest.skipUnless(os.environ.get("QUANT_BENCH_HARNESS_TESTS") == "1", "requires the selected native harnesses")
class NativeHarnessTests(unittest.TestCase):
    def test_native_profiles_with_local_provider(self):
        from harbor_matrix import exercise
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        exercise(Path(os.environ["QUANT_BENCH_TEST_CONFIG"]), folder,
                 ["factor_large_cap_daily"], ["pi", "dataelf", "deepseekharness"])
