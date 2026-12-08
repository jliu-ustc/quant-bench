from argparse import Namespace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import yaml

from quant_bench import cli
from quant_bench.run_config import ConfigError, configure, prepare_pi_profile
from quant_bench.agent.adapters import ADAPTERS
from test_benchmark import ROOT


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.directory / "operator settings.yaml"
        self.task = self.directory / "a task.yaml"
        self.task.write_bytes((ROOT / "tests/tasks/factor/cn_001.yaml").read_bytes())
        self.cfg = {
            "task": self.task.name, "runs_dir": "results here", "harness": "deepseekharness",
            "harnesses": {"deepseekharness": {"model": "dsh-default", "api_key": "${MY_DSH_KEY}"},
                          "pi": {"model": "bench/test", "api_key": "${UNSET_PI_KEY}"}},
            "runtime": {"dsh_bin": sys.executable},
        }
        self.enterContext(patch.dict(os.environ, {"MY_DSH_KEY": "private-test-872"}, clear=True))
        self.stdout, self.stderr = io.StringIO(), io.StringIO()
        self.enterContext(redirect_stderr(self.stderr))
        self.enterContext(redirect_stdout(self.stdout))

    def resolve(self, method=None, **overrides):
        self.path.write_text(yaml.safe_dump(self.cfg))
        options = dict(config=self.path, target=method, task=None, runs_dir=None, library_dir=None,
                       factor_batch=None, dataelf=None, model=None)
        args = Namespace(**(options | overrides))
        configure(args, ADAPTERS, harbor=True)
        return args

    def test_paths_selection_and_precedence(self):
        with patch.dict(os.environ, {"QUANT_BENCH_DSH_MODEL": "from-shell"}):
            args = self.resolve(model="override")
            self.assertEqual((args.model,args.task,args.runs_dir), ("override",self.task,self.directory/"results here"))
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "private-test-872")
            self.assertEqual(self.resolve().model, "from-shell")
        self.assertFalse((self.directory/"results here").exists())

    def test_pi_limit_is_per_harness(self):
        self.cfg["runtime"].update(pi_bin=sys.executable, dataelf_bin=sys.executable)
        profile = dict(model="bench/test",api_key="test",base_url="http://localhost/v1")
        self.cfg["harnesses"].update(pi=dict(profile,max_tokens=32768,context_window=262144),dataelf=profile)
        self.assertEqual(self.resolve("pi").pi_max_tokens,32768)
        self.assertIsNone(self.resolve("dataelf").pi_max_tokens)
        for bad in [True,-1,"20",512000]:
            self.cfg["harnesses"]["pi"]["max_tokens"]=bad
            with self.assertRaisesRegex(ConfigError,"max_tokens"):
                self.resolve("pi")

    def test_native_profile_supports_custom_and_builtin_models(self):
        installed = self.directory / "native"
        installed.mkdir()
        config = {"providers": {"bench": {"models": [{"id": "custom", "maxTokens": 1000}]},
                                "openai": {"modelOverrides": {"builtin": {"reasoning": True}}}}}
        (installed / "models.json").write_text(json.dumps(config))
        (installed / "auth.json").write_text("{}")
        for model in ("bench/custom", "openai/builtin"):
            env = {"PI_CODING_AGENT_DIR": str(installed)}
            prefix, item = model.split("/")
            prepare_pi_profile(None, self.directory/item, env, model_name=model, max_tokens=8000)
            profile = Path(env["PI_CODING_AGENT_DIR"])
            result = json.loads((profile/"models.json").read_text())["providers"][prefix]
            if item == "custom":
                self.assertEqual(result["models"][0]["maxTokens"], 8000)
            else:
                self.assertEqual(result["modelOverrides"][item], {"reasoning": True, "maxTokens": 8000})
            self.assertTrue((profile/"auth.json").samefile(installed/"auth.json"))
        self.assertEqual(json.loads((installed/"models.json").read_text()), config)
        env = {"PI_CODING_AGENT_DIR": str(installed)}
        prepare_pi_profile(None, self.directory/"untouched", env, model_name="bench/custom")
        self.assertEqual(env["PI_CODING_AGENT_DIR"], str(installed))

    def test_research_source_configuration(self):
        papers = self.directory/"papers.sqlite"
        papers.touch()
        self.cfg["research"] = {"papers":papers.name, "news":None}
        self.assertEqual(self.resolve().research_corpus, {"papers":papers})
        for bad in [{"paper":papers.name},{"news":"absent.sqlite"},{"reports":1}]:
            self.cfg["research"]=bad
            with self.assertRaises(ConfigError):
                self.resolve()

    def test_runtime_and_secret_validation(self):
        self.assertEqual(self.resolve().market_data_concurrency,8)
        self.cfg["runtime"]["market_data_concurrency"]=4
        self.assertEqual(self.resolve().market_data_concurrency,4)
        for obj, update, message in [
            (self.cfg["runtime"], {"market_data_concurrency":False}, "market_data_concurrency"),
            (self.cfg, {"harnes":"pi"}, "harnes"), (self.cfg, {"task":"absent.yaml"}, "absent.yaml"),
            (self.cfg["runtime"], {"dsh_bin":"./missing"}, "dsh_bin"),
            (self.cfg["harnesses"]["deepseekharness"], {"api_key":"${MISSING}"}, "MISSING"),
            (self.cfg["harnesses"]["deepseekharness"], {"model":""}, "model")
        ]:
            with self.subTest(update=update), patch.dict(os.environ, {k:"" for k in ("QUANT_BENCH_DSH_BIN", "QUANT_BENCH_API_KEY")}), patch.dict(obj,update), self.assertRaisesRegex(ConfigError,message):
                self.resolve()

    def test_yaml_parse_error_keeps_credentials_out_of_terminal(self):
        self.path.write_text("api_key: [private-test-872\n")
        with patch.object(sys, "argv", ["quant-bench", "run", "--config", str(self.path)]), self.assertRaises(SystemExit):
            cli.main()
        self.assertNotIn("private-test-872", self.stderr.getvalue())
        self.assertIn("YAML", self.stderr.getvalue())
