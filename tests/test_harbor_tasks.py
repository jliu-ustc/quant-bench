"""The public Harbor package and the private verifier share one task identity."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from quant_bench.harbor import load_json, package_id
from quant_bench.harbor.matrix import prepare, inputs, task_path
from quant_bench.run_config import resource_root
from quant_bench.research.protocol import instructions


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(tmp)
        self.config = self.directory / "run.yaml"
        self.profile = {"type":"external", "command":["python","./my_client.py"]}
        self.task = "factor_cn_1d_easy"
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

    def test_duplicate_or_bad_window_rejected(self):
        for override in [{"tasks":[self.task,self.task]}, {"windows":[4]}, {"repeats":0}]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.prepare([self.group | override])
