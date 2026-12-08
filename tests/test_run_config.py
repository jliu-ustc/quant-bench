import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import yaml

from quant_bench import cli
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

    def invoke(self, *options):
        self.path.write_text(yaml.safe_dump(self.cfg))
        with patch.object(sys, "argv", ["quant-bench", "run", "--config", str(self.path), *options]):
            cli.main()

    def test_paths_selection_and_precedence(self):
        with patch.object(cli, "_run") as run, patch.dict(os.environ, {"QUANT_BENCH_DSH_MODEL": "from-shell"}):
            self.invoke("--model", "from-cli")
            args = run.call_args.args[0]
            self.assertEqual((args.model, args.task, args.runs_dir), ("from-cli", self.task, self.directory/"results here"))
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "private-test-872")
            self.invoke()
            self.assertEqual(run.call_args.args[0].model, "from-shell")
        self.invoke("--check-config")
        self.assertIn("dsh-default", self.stdout.getvalue())
        self.assertFalse((self.directory/"results here").exists())

    def test_research_paths(self):
        papers = self.directory / "papers.sqlite"
        papers.touch()
        self.cfg.update(research={"papers": papers.name, "news": None}, research_corpus="legacy.sqlite")
        with patch.object(cli, "_run") as run:
            self.invoke()
            self.assertEqual(run.call_args.args[0].research_corpus, {"papers": papers})
            self.invoke("--research-corpus", str(papers))
            self.assertEqual(run.call_args.args[0].research_corpus, papers)
            with patch.object(sys, "argv", ["quant-bench", "mcp", str(self.task), "--config", str(self.path)]):
                cli.main()
                self.assertEqual(run.call_args.args[0].research_corpus, {"papers": papers})
            self.cfg["research"] = {"news": None}
            self.invoke()
            self.assertEqual(run.call_args.args[0].research_corpus, {})
        for bad in ({"paper": papers.name}, {"news": "absent.sqlite"}, {"reports": 1}):
            self.cfg["research"] = bad
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                self.invoke("--check-config")

    def test_market_concurrency_default_override_and_invalid_values(self):
        with patch.object(cli, "_run") as run:
            self.invoke()
            self.assertEqual(run.call_args.args[0].market_data_concurrency, 8)
            self.cfg["runtime"]["market_data_concurrency"] = 4
            self.invoke()
            self.assertEqual(run.call_args.args[0].market_data_concurrency, 4)
        for value in (0, -1, True, "8", 2.5, None):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.cfg["runtime"]["market_data_concurrency"] = value
                self.invoke("--check-config")
            self.assertIn("runtime.market_data_concurrency", self.stderr.getvalue())

    def test_selected_key_and_model_are_required(self):
        for field, value, expected in [("api_key", "${MISSING}", "MISSING"),
                                       ("api_key", None, "api_key"), ("model", "", "model")]:
            with self.subTest(field=field, value=value):
                with patch.dict(self.cfg["harnesses"]["deepseekharness"], {field: value}), self.assertRaises(SystemExit) as error:
                    self.invoke()
                self.assertEqual(error.exception.code, 2)
                self.assertIn(expected, self.stderr.getvalue())
        self.assertNotIn("private-test-872", self.stderr.getvalue())
        self.assertFalse((self.directory/"results here").exists())

    def test_unknown_setting_missing_task_and_executable(self):
        for obj, change, message in [(self.cfg, {"harnes": "pi"}, "harnes"), (self.cfg, {"task": "gone.yaml"}, "gone.yaml"),
                                     (self.cfg["runtime"], {"dsh_bin": "./missing"}, "runtime.dsh_bin")]:
            with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(SystemExit):
                self.invoke()
            self.assertIn(message, self.stderr.getvalue())

    def test_invalid_task_is_rejected_before_launch(self):
        self.task.write_text("kind: factor\n")
        with self.assertRaises(SystemExit) as error:
            self.invoke()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("字段无效", self.stderr.getvalue())
        self.assertFalse((self.directory/"results here").exists())

    def test_yaml_parse_error_keeps_credentials_out_of_terminal(self):
        self.path.write_text("api_key: [private-test-872\n")
        with patch.object(sys, "argv", ["quant-bench", "run", "--config", str(self.path)]), self.assertRaises(SystemExit):
            cli.main()
        self.assertNotIn("private-test-872", self.stderr.getvalue())
        self.assertIn("YAML", self.stderr.getvalue())
