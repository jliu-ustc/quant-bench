"""The same inventory check runs against a checkout or an installed wheel."""
from collections import Counter
import tempfile
from pathlib import Path
import unittest
from quant_bench.contracts import Task
from quant_bench.harbor.matrix import freeze
from quant_bench.harbor.matrix import public_package
from quant_bench.run_config import resource_root
from quant_bench.walk_forward import expand


class PackageTests(unittest.TestCase):
    def test_release_inventory_and_frozen_tasks(self):
        root = resource_root()
        self.assertTrue((root / "run.example.yaml").is_file())
        self.assertTrue((root / "collect.example.yaml").is_file())
        from quant_bench.collect import market_cn, market_us
        self.assertTrue(market_cn.published_index_changes())
        self.assertTrue(market_us.CONSTITUENTS.is_file())
        import quant_bench
        package = Path(quant_bench.__file__).parent
        for kind in ("cpu", "gpu"):
            for filename in ("Dockerfile", "requirements.txt"):
                self.assertTrue((package / "research/images" / kind / filename).is_file())
        for filename in ("history.py", "infer.py", "allocate.py", "audit_worker.py"):
            self.assertTrue((package / "evaluation/drivers" / filename).is_file())
        counts = Counter()
        ids = set()
        with tempfile.TemporaryDirectory() as tmp:
            for path in sorted((root / "tasks").glob("*/*/task.yaml")):
                task = Task.load(path)
                counts[task.kind] += 1
                public = Path(tmp) / "instructions" / task.id
                public_package(task, public)
                prompt = (public / "instruction.md").read_text()
                self.assertTrue(prompt.startswith("You are "))
                self.assertIn(f"Task ID: {task.id}.", prompt)
                self.assertEqual(prompt.count(task.objective), 1)
                headings = [line for line in prompt.splitlines() if line.startswith("## ")]
                self.assertEqual(headings, ["## Objective", "## Raw inputs", "## Submission", "## Evaluation", "## Tools and budget"])
                self.assertNotIn(str(task.test[0]), prompt)
                if task.kind == "factor" and task.difficulty == "hard":
                    self.assertEqual(expand(task), [task])
                    self.assertEqual(len(task.mining_rules.windows), 3)
                for fold in expand(task):
                    self.assertNotIn(fold.id, ids)
                    ids.add(fold.id)
                    frozen = Path(tmp) / "tasks" / fold.id
                    freeze(fold, frozen)
                    other = Task.load(frozen / "task.yaml")
                    expected_sources = {"arxiv", "openreview", "github", "akshare_news", "akshare_reports",
                                        "cninfo_announcements", "alternative_news_cctv", "financial_statements"}
                    self.assertEqual(set(other.research_sources), expected_sources)
                    self.assertEqual(fold.primary_metric, other.primary_metric)
                    self.assertEqual(fold.test, other.test)
                    if fold.diagnosis == "audit":
                        self.assertEqual(fold.diagnosis_rules, other.diagnosis_rules)
                        public = Path(tmp) / "public" / fold.id
                        public_package(fold, public)
                        self.assertFalse((public / "private").exists())
                        self.assertNotIn(fold.diagnosis_rules.rule, (public / "instruction.md").read_text())
        self.assertEqual(counts, dict.fromkeys(("diagnosis", "prediction", "factor", "portfolio", "end_to_end", "strategy_improvement"), 10))
        self.assertEqual(len(ids), 134)
