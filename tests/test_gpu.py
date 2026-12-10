"""No scheduler or GPU needed. Exercise both CLI dialects and the run-scoped tools."""
import asyncio
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
import yaml

from quant_bench.contracts import CandidateError, Task
from quant_bench.research.gpu import TOOLS, configure, eligible
from quant_bench.research.gpu import CLIBackend, JobSpec, read_outputs
from quant_bench.research.gateway.mcp_server import build_server
from quant_bench.runner import Run
from test_v3 import sample, fixture, set_prices

ROOT = Path(__file__).resolve().parents[1]


def example():
    return yaml.safe_load((ROOT/"run.example.yaml").read_text())["gpu"]


class GPU(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = example()
        self.config.update(enabled=True, max_jobs=2, total_gpu_seconds=10, timeout_seconds=4)
        self.cfg = self.config["backends"]["h_cluster"]
        self.cfg["commands"] = {op: [sys.executable, "-c", code, "{root}"] for op,code in {
            "submit": "print('created rjob_name: qb-123')",
            "status": "import pathlib,sys; print('rjob qb-123 (showname=):', (pathlib.Path(sys.argv[1])/'state').read_text())",
            "cancel": "import pathlib,sys; (pathlib.Path(sys.argv[1])/'cancelled').touch()"
        }.items()}

    def run_with_gpu(self, kind="prediction"):
        run = Run(sample(kind), None, self.base, gpu=configure(self.config, self.base))
        self.addCleanup(run.close)
        return run

    def fake_job(self, run):
        def snapshot(bundle, path, required):
            path.mkdir()
            (path/"train.py").write_text("print('ok')")
            return "hash"
        data = self.base/"data"
        data.write_text("authorized")
        run.research.mounts = [(data, "/data/train/features.csv")]
        with patch.object(run.research,"snapshot",side_effect=snapshot):
            result = run.dispatch("submit_gpu_job",dict(bundle_dir="code"),"first")
            self.assertEqual(run.dispatch("submit_gpu_job",dict(bundle_dir="code"),"first"),result)
        name = result["job_id"]
        root = run.gpu.jobs[name]["root"]
        (root/"state").write_text("Inqueue")
        self.assertEqual((root/"input/train/features.csv").read_text(),"authorized")
        return name, root

    def test_tools_and_permissions(self):
        settings = example()
        self.assertTrue(settings.pop("enabled"))
        self.assertEqual(configure(settings, self.base)["name"], settings["backend"])
        self.assertIsNone(configure(dict(settings, enabled=False), self.base))
        run = self.run_with_gpu()
        for harness in ("pi","deepseekharness","dataelf","external"):
            run.harness = harness
            server = build_server(run)
            self.assertTrue(set(TOOLS) <= {t.name for t in asyncio.run(server.list_tools())})
            self.assertNotIn("charged_group",server.instructions)
        self.assertFalse(eligible(sample("diagnosis")))
        improved = Task.load(Path(__file__).resolve().parents[1] / "Legacy/tasks/strategy_improvement/rebalance_medium_001/task.yaml")
        self.assertTrue(eligible(improved))
        for k in ("factor", "portfolio","prediction","end_to_end"):
            self.assertTrue(eligible(sample(k)))
        self.config["max_concurrent_jobs"] = 2
        with self.assertRaises(ValueError):
            configure(self.config,self.base)

    def test_wait_cancel_timeout_and_cleanup(self):
        run = self.run_with_gpu()
        name, root = self.fake_job(run)
        with self.assertRaises(CandidateError):
            run.dispatch("submit_gpu_job",dict(bundle_dir="second"),"second")
        with self.assertRaises(CandidateError):
            run.dispatch("get_gpu_job",dict(job_id="foreign"),"foreign")
        deadline = run.deadline
        run.dispatch("wait_gpu_job",dict(job_id=name,seconds=1),"w")
        self.assertGreater(run.deadline-deadline,.9)
        (root/"state").write_text("Running")
        (root/"metadata.json").write_text(json.dumps(dict(start_time=time.time()-6)))
        self.assertEqual(run.dispatch("get_gpu_job",dict(job_id=name),"g")["status"], "TIMEOUT")
        self.assertTrue((root/"cancelled").exists())
        run.close()
        self.assertFalse(root.exists())

    def test_unfinished_job_is_cancelled_on_exit(self):
        run = self.run_with_gpu()
        _, root = self.fake_job(run)
        with patch.object(run.gpu.backend, "cancel") as cancel:
            result = run.finish("agent_exit_1")
            cancel.assert_called_once_with("qb-123")
        self.assertEqual(result["gpu_usage"]["jobs"][0]["status"], "CANCELLED")
        self.assertFalse(root.exists())

    def test_total_limit_shortens_last_job(self):
        run = self.run_with_gpu()
        name, root = self.fake_job(run)
        (root/"metadata.json").write_text(json.dumps(dict(elapsed=8., start_time=time.time()-8)))
        run.dispatch("cancel_gpu_job",dict(job_id=name),"x")
        def snapshot(bundle, path, required):
            path.mkdir()
            (path/"train.py").write_text("pass")
            return "hash"
        with patch.object(run.research,"snapshot",side_effect=snapshot):
            r = run.dispatch("submit_gpu_job",dict(bundle_dir="second"),"two")
            self.assertEqual(run.gpu.jobs[r["job_id"]]["timeout"], 2)
            run.dispatch("cancel_gpu_job",dict(job_id=r["job_id"]),"stop")
            with self.assertRaises(CandidateError):
                run.dispatch("submit_gpu_job",dict(bundle_dir="third"),"three")

    def test_scheduler_timeout_retries_without_losing_finished_files(self):
        run = self.run_with_gpu()
        name, root = self.fake_job(run)
        (root/"metadata.json").write_text(json.dumps(dict(start_time=time.time()-7, elapsed=1.,
                                                          isolated=True, exit_code=0)))
        (root/"output"/"weights").write_bytes(b"done")
        with patch.object(run.gpu.backend, "status", side_effect=subprocess.TimeoutExpired("status",15)):
            answer=run.dispatch("get_gpu_job",dict(job_id=name),"transient")
        self.assertTrue(answer["status_pending"])
        self.assertEqual(answer["status"], "RUNNING")
        self.assertTrue((root/"output"/"weights").is_file())
        (root/"state").write_text("Succeeded")
        with patch("quant_bench.research.gpu.deliver") as send:
            self.assertEqual(run.dispatch("get_gpu_job",dict(job_id=name),"fresh")["status"], "SUCCEEDED")
            send.assert_called_once_with(None,name,{"weights":b"done"})

    def test_exit_and_collection(self):
        run = self.run_with_gpu()
        name, root = self.fake_job(run)
        (root/"state").write_text("Succeeded")
        (root/"metadata.json").write_text(json.dumps(dict(start_time=time.time(),isolated=True,exit_code=0,elapsed=1.25)))
        (root/"output"/"model").write_bytes(b"model")
        with patch("quant_bench.research.gpu.deliver") as send:
            r = run.dispatch("get_gpu_job",dict(job_id=name),"g")
            self.assertEqual(r["remaining_gpu_seconds"],8.75)
            self.assertEqual(r["output_dir"],"/work/gpu_outputs/"+name)
            send.assert_called_once_with(None,name,{"model":b"model"})
        self.assertEqual(run.finish("completed")["gpu_usage"]["gpu_seconds"],1.25)

    def test_user_cancel_and_fail_closed(self):
        run = self.run_with_gpu()
        name, root = self.fake_job(run)
        self.assertEqual(run.dispatch("cancel_gpu_job",dict(job_id=name),"c")["status"],"CANCELLED")
        self.assertTrue((root/"cancelled").exists())
        with self.assertRaises(ValueError):
            run.gpu.backend.collect("qb-123")
        (root/"output"/"link").symlink_to(root/"worker.py")
        with self.assertRaises(ValueError):
            read_outputs(root/"output",1<<20)

    def test_slurm_history_and_bad_command(self):
        cfg = self.config["backends"]["slurm_cluster"]
        cfg["commands"] = {op:[sys.executable,"-c",f"print({output!r})"] for op,output in
                           dict(submit="481;cluster",status="",history=" COMPLETED",cancel="").items()}
        backend = CLIBackend(cfg)
        job = backend.submit(JobSpec("a",self.base,30,1024))
        self.assertEqual(job,"481")
        self.assertEqual(backend.status(job),"SUCCEEDED")
        cfg["commands"]["submit"]="sbatch script"
        with self.assertRaises(ValueError):
            CLIBackend(cfg)

    @unittest.skipUnless(os.getenv("QUANT_BENCH_DOCKER_TESTS")=="1", "requires Docker")
    def test_real_cpu_sandbox_roundtrip(self):
        run = self.run_with_gpu()
        set_prices(run.session,fixture(run.task))
        code="from pathlib import Path\nPath('code').mkdir()\nPath('code/train.py').write_text('print(1)')"
        self.assertEqual(run.dispatch("run_python",{"source":code},"py")["exit_code"],0)
        name = run.dispatch("submit_gpu_job",dict(bundle_dir="code"),"s")["job_id"]
        root = run.gpu.jobs[name]["root"]
        (root/"output"/"result").write_text("123")
        (root/"metadata.json").write_text(json.dumps(dict(start_time=time.time(),isolated=True,exit_code=0,elapsed=.1)))
        (root/"state").write_text("Succeeded")
        result=run.dispatch("get_gpu_job",dict(job_id=name),"g")
        read=f"print(open('{result['output_dir']}/result').read())"
        self.assertIn("123",run.dispatch("run_python",dict(source=read),"read")["output"])
