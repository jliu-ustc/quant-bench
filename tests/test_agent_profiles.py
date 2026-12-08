"""Profile dispatch, credential boundaries and compatibility with published matrices."""
from argparse import Namespace
import json
import io
from contextlib import redirect_stdout
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from quant_bench import cli
from quant_bench.agent.adapters import ADAPTERS
from quant_bench.harbor import ROOT
from quant_bench.harbor.profiles import launch_profile
from quant_bench.harbor.replay import agent_profile
from quant_bench.run_config import ConfigError, configure


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"CLIENT_KEY": "test-only-value"}, clear=True))
        self.path = self.tmp / "run.yaml"
        self.profile = {"type": "external", "command": [sys.executable, "./my agent.py"],
                        "api_key": "${CLIENT_KEY}", "max_tokens": 8192, "model": "model-a"}
        self.cfg = {"task": str(ROOT / "examples/factor/cn_daily_001.yaml"), "runs_dir": "out",
                    "harness": "mine", "harnesses": {"mine": self.profile,
                    "unused": {"type": "pi", "api_key": "${UNAVAILABLE_KEY}"}}}

    def load(self, target=None, model=None, harbor=False):
        self.path.write_text(yaml.safe_dump(self.cfg))
        args = Namespace(config=self.path, target=target, model=model, task=None,
                         runs_dir=None, library_dir=None, factor_batch=None, dataelf=None)
        configure(args, ADAPTERS, harbor=harbor)
        return args

    def test_yaml_only_with_no_installed_native_client(self):
        self.profile["env"] = {"OTHER_API_KEY": "${CLIENT_KEY}", "EXTRA": "yes"}
        args = self.load()
        self.assertEqual((args.agent, args.adapter, args.model), ("mine", "external", "model-a"))
        self.assertEqual(args.external_command, [sys.executable, str(self.tmp / "my agent.py")])
        self.assertEqual(args.external_env["QUANT_BENCH_MAX_TOKENS"], "8192")
        self.assertEqual(args.external_env["OTHER_API_KEY"], "test-only-value")
        self.assertNotIn("QUANT_BENCH_API_KEY", os.environ)
        self.assertNotIn("test-only-value", str(args.external_command))
        self.assertEqual(self.load("mine", "bare-model", harbor=True).model, "bare-model")

    def test_direct_cli_resolves_new_name_and_checks_without_launch(self):
        self.path.write_text(yaml.safe_dump(self.cfg))
        output = io.StringIO()
        with patch.dict(os.environ, {"QUANT_BENCH_CONFIG": str(self.path)}), \
                patch.object(sys, "argv", ["quant-bench", "run", "mine", "--check-config"]), \
                patch.object(cli, "_run") as run, redirect_stdout(output):
            cli.main()
            run.assert_not_called()
        self.assertIn("mine", output.getvalue())
        self.assertNotIn("test-only-value", output.getvalue())

    def test_flag_environment_and_default_precedence(self):
        self.cfg["harnesses"]["second"] = {"type": "external", "command": [sys.executable]}
        os.environ["QUANT_BENCH_AGENT"] = "second"
        self.assertEqual(self.load().agent, "second")
        self.assertEqual(self.load("mine").agent, "mine")
        with self.assertRaisesRegex(ConfigError, "missing"):
            self.load("missing")

    def test_reject_ambiguous_or_unsafe_settings(self):
        for update in ({"type": "unregistered"}, {"type": None}, {"command": "python -c run"},
                       {"command": []}, {"command": [sys.executable, 7]}, {"command": ["./absent"]},
                       {"env": {"QUANT_BENCH_MCP": "spoof"}}, {"env": {"QB_SNAPSHOT_CN": "x"}},
                       {"max_tokens": False}, {"api_key": "${MISSING}"}, {"base_url": "bad"},
                       {"extra_field": "unsupported"}):
            with self.subTest(update=update), patch.dict(self.profile, update), self.assertRaises(ConfigError):
                self.load()

    def test_builtins_keep_implicit_type_and_allow_aliases(self):
        self.cfg["runtime"] = dict(dsh_bin=sys.executable, pi_bin=sys.executable, dataelf_bin=sys.executable)
        for kind in ("pi", "dataelf", "deepseekharness"):
            profile = {"model": "provider/test", "api_key": "${CLIENT_KEY}", "base_url": "http://localhost/v1"}
            self.cfg["harnesses"][kind] = profile
            self.cfg["harnesses"]["alias"] = dict(profile, type=kind)
            self.assertEqual(self.load(kind).adapter, kind)
            alias = self.load("alias")
            self.assertEqual((alias.agent, alias.adapter), ("alias", kind))

    def test_harbor_materializes_only_named_profile_and_preserves_tasks(self):
        matrix = ROOT / "harbor/harbor-audit-18.json"
        original = json.loads(matrix.read_text())
        self.path.write_text(yaml.safe_dump(self.cfg))
        args = Namespace(config=self.path, job_name="job", matrix=matrix, profile="mine",
                         jobs_dir=self.tmp, model=None)
        with patch("quant_bench.harbor.profiles.subprocess.run", return_value=Namespace(returncode=0)):
            launch_profile(args)
            with self.assertRaises(ConfigError):
                launch_profile(args)
        raw = (self.tmp / "job.json").read_text()
        job = json.loads(raw)
        self.assertEqual(job["tasks"], original["tasks"])
        self.assertEqual(len(job["agents"]), 1)
        self.assertEqual(agent_profile(job["agents"][0]), "mine")
        self.assertEqual(job["agents"][0]["model_name"], "model-a")
        for value in ("test-only-value", "CLIENT_KEY", "my agent.py"):
            self.assertNotIn(value, raw)
        self.assertEqual(json.loads(matrix.read_text()), original)

    def test_legacy_matrix_profiles_for_replay(self):
        for name in ("Pi", "DataElf", "DeepSeekHarness", "External"):
            self.assertEqual(agent_profile({"import_path": "quant_bench.harbor.agents:" + name}), name.lower())
