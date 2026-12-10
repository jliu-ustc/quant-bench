"""The public Harbor package and the private verifier share one task identity."""
from argparse import Namespace
import json
import io
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from quant_bench.harbor import load_json, package_id
from quant_bench.harbor.matrix import launch, prepare, inputs, task_path
from quant_bench.harbor.session import session
from quant_bench.run_config import resource_root
from quant_bench.research.protocol import instructions


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(tmp)
        self.config = self.directory / "run.yaml"
        self.profile = {"type":"external", "command":["python","./my_client.py"]}
        self.task = "factor_large_cap_daily"
        self.group = dict(tasks=[self.task], methods=["fixture"], windows=[1])

    def prepare(self, groups):
        self.config.write_text(yaml.safe_dump(dict(snapshots={"cn":"market"},harnesses={"fixture":self.profile},matrix=groups)))
        with patch("quant_bench.harbor.matrix.LocalSnapshotStore") as store:
            market = store.return_value.__enter__.return_value
            market.snapshot_id, market.snapshot_sha256, market.max_cutoff_date = "demo","digest",None
            return prepare(self.config,self.directory/"experiment")

    def test_shared_task_and_external_relative_reference(self):
        job, other = self.prepare([self.group, self.group | {"repeats":3,"budget":{"max_trials":2}}])
        self.assertEqual(other["n_attempts"], 3)
        exp = self.directory/"experiment"
        ids = list((exp/"tasks").iterdir())
        self.assertEqual(len(ids),1)
        trial = exp/"group-002/attempt"
        trial.mkdir(parents=True)
        (trial/"config.json").write_text(json.dumps({"task":other["tasks"][0]}))
        task, snap, group = inputs(trial)
        self.assertEqual(task.max_trials,2)
        self.assertEqual(snap["sha256"],"digest")
        self.assertIsNone(snap["cutoff_date"])
        public = Path(other["tasks"][0]["path"])
        self.assertEqual(package_id(public),task.id)
        self.assertEqual((public/"instruction.md").read_text(),instructions(task))
        self.assertFalse((trial/"task.json").exists())
        self.assertNotIn("my_client",json.dumps(other))
        self.assertEqual(task_path("experiment/tasks/"+task.id+"/task.yaml",self.directory),ids[0]/"task.yaml")
        with self.assertRaisesRegex(ValueError,"relative"):
            task_path(str(ids[0]/"task.yaml"),self.directory)

    def test_running_batch_keeps_client_settings_after_yaml_edit(self):
        (self.directory / "pi").symlink_to(sys.executable)
        (self.directory / "market").mkdir()
        (self.directory / "market/manifest.json").write_text("{}")
        observed, private_files = [], []

        def write_config(limit, groups):
            profile = dict(type="pi", model="test/pi", api_key="${TEST_PI_KEY}",
                           base_url="http://localhost:8081/v1", max_tokens=limit)
            cfg = dict(runtime={"pi_bin": "./pi"}, snapshots={"cn": "market"},
                       harnesses={"fixture": profile}, matrix=[self.group] * groups)
            self.config.write_text(yaml.safe_dump(cfg))

        class SessionConfigured(Exception):
            pass

        def capture(args):
            observed.append((args.pi_max_tokens, os.environ["QUANT_BENCH_PI_BIN"]))
            raise SessionConfigured

        def run_group(command, *, env, check):
            job = load_json(Path(command[-1]))
            trial = Path(job["jobs_dir"]) / job["job_name"] / "trial"
            directory = trial / "quantbench"
            directory.mkdir(parents=True)
            package = Path(job["tasks"][0]["path"])
            (trial / "config.json").write_text(json.dumps({"task": {"path": str(package)}}))
            task = trial.parent.parent / "tasks" / package.name / "task.yaml"
            private_files.append(Path(env["QUANT_BENCH_CONFIG"]))
            with patch.dict(os.environ, env, clear=True), patch.object(sys, "stdin", io.StringIO("null\n")), \
                    patch.object(sys, "argv", ["session", str(task), str(directory), "fixture", "test/pi"]), \
                    patch("quant_bench.harbor.session.open_market_backend", side_effect=capture), \
                    self.assertRaises(SessionConfigured):
                session(io.StringIO())
            if len(observed) == 1:
                write_config(6144, 1)

        write_config(32768, 2)
        with patch.dict(os.environ, {"TEST_PI_KEY": "fixture-key"}, clear=True), \
                patch("quant_bench.harbor.matrix.binary", return_value="harbor"), \
                patch("quant_bench.harbor.matrix.LocalSnapshotStore") as store, \
                patch("quant_bench.harbor.matrix.subprocess.run", side_effect=run_group), \
                patch("quant_bench.harbor.summary.refresh"), patch("quant_bench.harbor.summary.print_job_scores"):
            snap = store.return_value.__enter__.return_value
            snap.snapshot_sha256, snap.max_cutoff_date = "fixture", None
            launch(self.config)
            launch(self.config)
        self.assertEqual(observed, [(n, str(self.directory / "pi")) for n in (32768, 32768, 6144)])
        self.assertEqual(private_files[0], private_files[1])
        self.assertNotEqual(private_files[1], private_files[2])
        self.assertTrue(all(not p.exists() for p in private_files))

    def test_duplicate_or_bad_window_rejected(self):
        for override in [{"tasks":[self.task,self.task]}, {"windows":[4]}, {"repeats":0}]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.prepare([self.group | override])
