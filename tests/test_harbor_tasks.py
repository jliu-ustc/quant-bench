import json
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from quant_bench.runner import Run
from test_benchmark import TestSkill
from unittest.mock import Mock, patch

import pandas as pd

import yaml
from mcp import Client

from quant_bench import harbor as harbor_site
from quant_bench.harbor import tasks as harbor_tasks
from quant_bench.contracts import Task
from quant_bench.harbor import frozen_run
from quant_bench.research.gateway.mcp_server import build_server
from quant_bench.research.protocol import instructions
from test_benchmark import sample


class HarborTaskIdentityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(harbor_tasks, "ROOT", self.root))
        self.enterContext(patch.object(harbor_site, "ROOT", self.root))

    def add_task(self, kind, filename, task_id):
        path = self.root / "tasks" / kind / filename
        path.parent.mkdir(exist_ok=True, parents=True)
        data = sample(kind).model_dump(mode="json", exclude_none=True)
        data["id"] = task_id
        path.write_text(yaml.safe_dump(data))
        return path

    def test_packages_use_ids_across_multiple_tasks_of_one_kind(self):
        official = {}
        for kind, filename, task_id in [
            ("factor", "first.yaml", "signal-a"),
            ("factor", "other.yml", "signal-b"),
            ("portfolio", "allocation.yaml", "portfolio-a"),
            ("prediction", "model.yaml", "model-a"),
        ]:
            official[task_id] = self.add_task(kind, filename, task_id)
        harbor_tasks.generate()
        harbor = self.root / "harbor"
        self.assertEqual(list(harbor.iterdir()), [harbor / "tasks"])
        packages = list((harbor / "tasks").iterdir())
        self.assertEqual({p.name for p in packages}, set(official))
        for package in packages:
            task_id = harbor_site.package_id(package)
            self.assertEqual(task_id, package.name)
            self.assertEqual(harbor_site.task_source(task_id), official[task_id])

    def test_adding_a_task_preserves_operator_job_configs(self):
        self.add_task("factor", "first.yaml", "signal-a")
        harbor_tasks.generate()
        harbor = self.root / "harbor"
        config = {"tasks": [{"path": "harbor/tasks/signal-a"}],
                  "agents": [{"import_path": "example:Agent", "model_name": "custom/model"}],
                  "n_concurrent_trials": 3}
        files = {harbor / "harbor-matrix.json": json.dumps(config, indent=4) + "\n",
                 harbor / "harbor-pi-portfolio.json": json.dumps(dict(config, n_concurrent_trials=1))}
        for path, content in files.items():
            path.write_bytes(content.encode())
        self.add_task("factor", "second.yaml", "signal-b")
        harbor_tasks.generate()
        self.assertTrue((harbor / "tasks/signal-b/instruction.md").is_file())
        for path, content in files.items():
            self.assertEqual(path.read_bytes(), content.encode())

    def test_published_configs_run_from_a_relocated_checkout(self):
        checkout = Path(__file__).resolve().parents[1]
        destination = self.root / "moved checkout"
        for name in ("harbor", "tasks", "examples"):
            shutil.copytree(checkout / name, destination / name)
        with patch.object(harbor_site, "ROOT", destination):
            for name in ("harbor-matrix.json", "harbor-pi-portfolio.json"):
                config = json.loads((destination / "harbor" / name).read_text())
                for entry in config["tasks"]:
                    relative = Path(entry["path"])
                    self.assertFalse(relative.is_absolute())
                    task_id = harbor_site.package_id(destination / relative)
                    source = harbor_site.task_source(task_id)
                    self.assertEqual(yaml.safe_load(source.read_text())["id"], task_id)

    def test_example_origin_and_cross_directory_duplicate_ids(self):
        path = self.add_task("factor", "demo.yaml", "demo")
        example = self.root / "examples/factor/demo.yaml"
        example.parent.mkdir(parents=True)
        path.rename(example)
        harbor_tasks.generate()
        self.assertEqual(harbor_site.task_source("demo"), example)
        self.add_task("factor", "other.yaml", "demo")
        with self.assertRaisesRegex(ValueError, "duplicate task ID"):
            harbor_tasks.generate()

    def test_published_guide_is_forwarded_only_once(self):
        path = self.add_task("portfolio", "allocation.yaml", "portfolio-a")
        guide = self.root / "guide.md"
        guide.write_text("Additional public market guidance.")
        harbor_tasks.generate(skill_file=guide)
        prompt = (self.root / "harbor/tasks/portfolio-a/instruction.md").read_text()
        task = Task.load(path)
        self.assertEqual(prompt, instructions(task, skill_file=guide))
        self.assertEqual(prompt.count(guide.read_text()), 1)
        run = Run(task, TestSkill(), self.root / "runs")
        self.addCleanup(run.close)
        run.task_instruction = prompt
        guide.unlink()
        self.assertEqual(build_server(run, skill_file=guide).instructions, prompt)

    def test_duplicate_ids_rejected_before_writing_packages(self):
        self.add_task("factor", "first.yaml", "duplicate")
        self.add_task("portfolio", "also.yaml", "duplicate")
        with self.assertRaisesRegex(ValueError, "duplicate task ID duplicate"):
            harbor_tasks.generate()
        self.assertFalse((self.root / "harbor" / "tasks").exists())

    def test_grader_uses_only_the_requested_trials_frozen_run(self):
        run = self.root / "job/trial-a/quantbench/runs/factor_run"
        run.mkdir(parents=True)
        (run / "result.json").write_text(json.dumps({"task_id": "factor-a", "submitted": True}))
        self.assertEqual(frozen_run(self.root / "job/trial-a", "factor-a"), run)
        with self.assertRaisesRegex(ValueError, "frozen task ID"):
            frozen_run(self.root / "job/trial-a", "factor-b")
        self.assertIsNone(frozen_run(self.root / "job/trial-b", "factor-a"))


class PublishedPromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_official_prompts_match_mcp_and_exclude_private_periods(self):
        root = harbor_site.ROOT
        for kind in ("factor", "portfolio", "prediction"):
            paths = sorted(p for group in ("tasks", "examples")
                           for p in (root / group / kind).glob("*") if p.suffix in {".yaml", ".yml"})
            self.assertTrue(paths, kind)
            for path in paths:
                with self.subTest(task=path.stem):
                    task = Task.load(path)
                    published = (root / "harbor/tasks" / task.id / "instruction.md").read_bytes()
                    store = None
                    if task.dynamic_universe:
                        # MCP initialization only needs a training calendar and point-in-time members.
                        store = Mock(snapshot_id="prompt", snapshot_sha256="0"*64, research_store=None)
                        dates = pd.bdate_range(*task.train)
                        store.calendar.return_value = dates
                        name = "AAPL" if task.market == "us" else "sh600000"
                        store.membership_panel.return_value = pd.DataFrame({name: True}, index=dates)
                    run = Run(task, TestSkill(), self.enterContext(tempfile.TemporaryDirectory()),
                              snapshot_store=store, library_dir=self.enterContext(tempfile.TemporaryDirectory()))
                    self.addCleanup(run.close)
                    for supplied in (None, published.decode("utf-8")):
                        run.task_instruction = supplied
                        async with Client(build_server(run), mode="legacy") as client:
                            self.assertEqual(client.instructions.encode("utf-8"), published)
                    prompt = published.decode("utf-8")
                    public = json.loads(prompt.splitlines()[-1])
                    self.assertEqual(public, task.public_config())
                    self.assertEqual(public["objective"], task.objective)
                    self.assertEqual(public["universe"], task.universe)
                    for field in ("train", "validation"):
                        self.assertEqual(public[field], [str(day) for day in getattr(task, field)])
                    self.assertEqual(prompt.count("Optional research sources"), int(bool(task.research_sources)))
                    for key in ("test", "admission", "factor_library_path", "factor_library_scope"):
                        self.assertNotIn(key, public)
                    for day in (*task.test, *(task.admission or ())):
                        self.assertNotIn(str(day), prompt)
                    changed = task.model_copy(update={"test": (date(2099, 7, 1), date(2099, 9, 30)), "admission": None})
                    self.assertEqual(instructions(changed), prompt)
