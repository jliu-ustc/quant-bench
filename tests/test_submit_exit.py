"""Only a successful, first final submission starts the exit grace period."""
import asyncio
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from quant_bench.agent import launch, supervision
from quant_bench.contracts import CandidateError
from quant_bench.runner import Run
from test_benchmark import TestSkill, sample


class SubmissionClockTests(unittest.TestCase):
    def make_run(self, kind="factor"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = Run(sample(kind), TestSkill(), tmp.name)
        self.addCleanup(run.close)
        return run

    def test_failed_submission_and_retry_do_not_start_or_extend_grace(self):
        run = self.make_run()
        notices = []
        run.on_frozen = notices.append
        with self.assertRaises(CandidateError):
            run.dispatch("submit_final", {"candidate": 1}, "invalid")
        self.assertIsNone(run.frozen_at)
        self.assertEqual(notices, [])
        args = {"source": "$close"}
        first = run.dispatch("submit_final", args, "ok")
        self.assertEqual(first["status"], "frozen")
        self.assertEqual(run.dispatch("submit_final", args, "ok"), first)
        with self.assertRaises(CandidateError):
            run.dispatch("submit_final", {"source": "$open"}, "other")
        self.assertIsNotNone(run.frozen_at)
        self.assertEqual(notices, [run.frozen_at])

    def test_prior_trial_only_starts_clock_on_selection(self):
        run = self.make_run("prediction")
        record = {"candidate": 1, "bundle": "submissions/1.bundle", "sha256": "fixture"}
        run.trials.append(record)
        self.assertIsNone(run.frozen_at)
        with patch.object(run.research, "remaining"):
            result = run.dispatch("submit_final", {"candidate": 1}, "select")
        self.assertEqual(result["status"], "frozen")
        self.assertIsNotNone(run.frozen_at)
        self.assertEqual(json.loads((run.report.path / "submissions/final.json").read_text()), record)

    @unittest.skipUnless(hasattr(os, "killpg"), "requires POSIX process groups")
    def test_native_driver_stops_lingering_process_and_grades_normally(self):
        run = self.make_run()
        root = run.report.path
        process = (root, [sys.executable, "-c", "import time; time.sleep(20)"], os.environ.copy(), root)
        def on_event(event, **fields):
            if event == "started":
                run.dispatch("submit_final", {"source": "$close"}, "freeze")
        run.report.progress = on_event
        with patch.object(launch, "prepared_agent", return_value=nullcontext(process)), \
                patch.object(launch, "EXIT_GRACE_SECONDS", .2):
            status, _ = launch.execute(run, SimpleNamespace(agent="pi"), None)
        elapsed = time.monotonic() - run.frozen_at
        self.assertGreaterEqual(elapsed, .19)
        self.assertLess(elapsed, 3.)
        self.assertEqual(status, "completed")
        with patch("quant_bench.runner.evaluate", return_value={"rank_ic": .2}):
            result = run.finish(status)
        self.assertEqual(result["status"], "scored")
        self.assertNotIn("agent_error", result)
        events = list(map(json.loads, (root/"events.jsonl").read_text().splitlines()))
        self.assertEqual(sum(e["event"] == "agent_stopped_after_freeze" for e in events), 1)


class HarborWaitTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.control = asyncio.StreamReader()
        self.exit = asyncio.Event()
        self.proc = SimpleNamespace(wait=self.wait)

    async def wait(self):
        await self.exit.wait()
        return 0

    def freeze(self, age=0.):
        payload = {"frozen_at": time.monotonic() - age}
        self.control.feed_data((json.dumps(payload) + "\n").encode())

    async def test_no_freeze_keeps_research_timeout(self):
        self.assertEqual(await supervision.wait_for_agent(self.proc, self.control, .02), "timeout")

    async def test_natural_exit_does_not_wait_for_notice(self):
        self.exit.set()
        status = await asyncio.wait_for(supervision.wait_for_agent(self.proc, self.control, 60), 1)
        self.assertEqual(status, "completed")

    async def test_frozen_gets_full_grace_even_at_research_deadline(self):
        self.freeze()
        asyncio.get_running_loop().call_later(.08, self.exit.set)
        self.assertEqual(await supervision.wait_for_agent(self.proc, self.control, .03), "completed")

    async def test_delayed_notification_uses_original_freeze_time(self):
        self.assertEqual(supervision.EXIT_GRACE_SECONDS, 5.)
        self.freeze(age=5.1)
        status = await asyncio.wait_for(supervision.wait_for_agent(self.proc, self.control, 60), 1)
        self.assertEqual(status, supervision.GRACE_EXPIRED)

    async def test_cancel_releases_the_control_reader(self):
        task = asyncio.create_task(supervision.wait_for_agent(self.proc, self.control, 60))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.control.feed_data(b"released\n")
        self.assertEqual(await self.control.readline(), b"released\n")
