"""Profile dispatch, credential boundaries and compatibility with published matrices."""
from argparse import Namespace
import json
import io
from contextlib import redirect_stdout
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from quant_bench import cli
from quant_bench.agent.runtime import ADAPTERS
from quant_bench.harbor import ROOT
from quant_bench.run_config import ConfigError, configure


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"CLIENT_KEY": "test-only-value"}, clear=True))
        self.path = self.tmp / "run.yaml"
        self.profile = {"type": "external", "command": [sys.executable, "./my agent.py"],
                        "api_key": "${CLIENT_KEY}", "max_tokens": 8192, "model": "model-a"}
        self.cfg = {"task": str(ROOT / "tasks/factor/factor_large_cap_daily/task.yaml"), "runs_dir": "out",
                    "harness": "mine", "harnesses": {"mine": self.profile,
                    "unused": {"type": "pi", "api_key": "${UNAVAILABLE_KEY}"}}}

    def load(self, target=None, model=None, harbor=False):
        self.path.write_text(yaml.safe_dump(self.cfg))
        args = Namespace(config=self.path, target=target, model=model, task=None,
                         runs_dir=None, library_dir=None, factor_batch=None, dataelf=None)
        configure(args, ADAPTERS, harbor=harbor)
        return args

    def test_deepseek_mcp_accepts_long_task_instructions_before_registering_tools(self):
        options = Namespace(model=None, timeout_ms=8000000)
        env = {"QUANT_BENCH_DSH_BIN": sys.executable}
        for prompt in ("short", "策略" * 6000):
            ADAPTERS["deepseekharness"](env, self.tmp, [], ["trial"], prompt, options)
            plugins = yaml.safe_load((self.tmp / "bench.patch.yml").read_text())[-1]["insert"]
            self.assertGreaterEqual(plugins[0]["config"]["maxInstructionBytes"],
                                    len(("### MCP server: bench\n\n" + prompt).encode()))
            self.assertEqual(plugins[1]["config"]["names"], ["mcp__bench__trial"])

    def test_dataelf_pi_watchdog_uses_effective_wall_budget(self):
        for wall_seconds in (5000, 8000, 9800, 11800):
            with self.subTest(wall_seconds=wall_seconds):
                env = {"DATAELF_PI_TIMEOUT_SECONDS": "1800"}
                options = Namespace(model="provider/test", dataelf=sys.executable,
                                    timeout_ms=wall_seconds * 1000)
                ADAPTERS["dataelf"](env, self.tmp, [], [], "task", options)
                self.assertEqual(env["DATAELF_PI_TIMEOUT_SECONDS"], str(wall_seconds))

    def test_yaml_only_with_no_installed_native_client(self):
        self.profile["env"] = {"OTHER_API_KEY": "${CLIENT_KEY}", "EXTRA": "yes"}
        args = self.load()
        self.assertEqual((args.agent, args.adapter, args.model), ("mine", "external", "model-a"))
        self.assertEqual(args.external_command, [os.path.abspath(sys.executable), str(self.tmp / "my agent.py")])
        self.assertEqual(args.external_env["QUANT_BENCH_MAX_TOKENS"], "8192")
        self.assertEqual(args.external_env["OTHER_API_KEY"], "test-only-value")
        self.assertNotIn("QUANT_BENCH_API_KEY", os.environ)
        self.assertNotIn("test-only-value", str(args.external_command))
        self.assertEqual(self.load("mine", "bare-model", harbor=True).model, "bare-model")

    def test_cli_delegates_to_harbor(self):
        with patch("quant_bench.harbor.matrix.launch") as launch, patch("sys.argv", ["quant-bench", "run", "--config", str(self.path)]):
            cli.main()
        launch.assert_called_once_with(self.path)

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

    def test_supervisor_import_without_evaluator_dependencies(self):
        script = (
            "import sys\n"
            "sys.modules.update(numpy=None, mcp=None)\n"
            "from quant_bench.agent.runtime import wait_for_agent\n"
        )
        subprocess.run([sys.executable, "-B", "-c", script], check=True,
                       env=dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1])))

    def test_frozen_research_mode_and_database(self):
        from argparse import Namespace
        from quant_bench.run_config import apply_frozen_research, freeze_research
        papers = self.tmp / "papers-v1.sqlite"
        papers.write_bytes(b"frozen database fixture")
        cfg = {"research": {"papers": papers.name}}
        online = freeze_research(cfg, self.tmp)
        cfg["research_online"] = False
        offline = freeze_research(cfg, self.tmp)
        self.assertEqual((offline["mode"], online["mode"]), ("offline", "online"))
        for record, expected in [(offline, False), (online, True)]:
            args = Namespace()
            apply_frozen_research(args, record)
            self.assertEqual(args.research_online, expected)
            self.assertEqual(args.research_corpus, {"papers": str(papers)})
        copy = papers.with_suffix(".copy")
        copy.write_bytes(papers.read_bytes())
        copy.replace(papers)
        apply_frozen_research(args, offline)
        cfg["research"]["news"] = "absent-news.sqlite"
        self.assertEqual(freeze_research(cfg, self.tmp, {"arxiv"})["files"].keys(), offline["files"].keys())
        papers.write_bytes(b"changed after preparation")
        with self.assertRaises(ConfigError):
            apply_frozen_research(args, offline)

    def test_only_selected_profile_is_materialized(self):
        from quant_bench.harbor.matrix import prepare
        self.cfg.update(matrix=[dict(tasks=["factor_large_cap_daily"], methods=["mine"], windows=[1])],
                        snapshots={"cn":"market"})
        self.path.write_text(yaml.safe_dump(self.cfg))
        with patch("quant_bench.harbor.matrix.LocalSnapshotStore") as store:
            snap = store.return_value.__enter__.return_value
            snap.snapshot_sha256, snap.snapshot_id = "test", "market"
            snap.max_cutoff_date = None
            job, = prepare(self.path, self.tmp / "experiment")
        self.assertEqual(job["agents"][0]["kwargs"], {"profile":"mine"})
        for credential in ("test-only-value", "CLIENT_KEY", "my agent.py"):
            self.assertNotIn(credential, json.dumps(job))
