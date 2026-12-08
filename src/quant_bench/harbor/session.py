"""Per-trial MCP service. Harbor runs the native executable on the other end of the pipe."""
import json
import os
import sys
import time
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

import yaml

from . import ROOT
from ..agent.adapters import ADAPTERS
from ..agent.dataelf import forward_dialogue, read_pi_log
from ..agent.failure import terminal_reason, output_tail
from ..agent.launch import prepared_agent, dsh_events
from ..agent.supervision import GRACE_EXPIRED, record_grace_stop
from ..cli import _open_market_backend
from ..contracts import Task
from ..progress import TerminalProgress
from ..run_config import configure, configure_data
from ..runner import Run


def session(pipe):
    task_path, directory = map(Path, sys.argv[1:3])
    harness, model = sys.argv[3:]
    config = Path(os.getenv("QUANT_BENCH_CONFIG") or ROOT / "run.yaml").resolve()
    command = json.loads(sys.stdin.readline())
    task = Task.load(task_path)
    args = Namespace(config=config, agent=harness, target=harness, task=task_path, task_definition=task,
                     runs_dir=directory / "runs", library_dir=Path(os.getenv("QB_HARBOR_FACTOR_LIBRARY", ROOT / "factor-library")),
                     factor_batch=None, dataelf=None, model=model, command=command, snapshot=None)
    if harness == "external" and command is not None:
        # Existing Harbor matrices can still supply a command directly.
        args.adapter = "external"
        args.external_command = command
        cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
        configure_data(args, cfg, config.parent)
    else:
        configure(args, ADAPTERS, harbor=True)
    adapter = args.adapter
    batch = os.getenv("QB_HARBOR_FACTOR_BATCH") if task.reference_library and task.admission else None
    if task.version == 2 and (getattr(args, "data_mode", "") == "online" or args.snapshot is None):
        raise ValueError("Harbor v2 requires a frozen market snapshot")
    with TerminalProgress(sys.stderr) as progress, _open_market_backend(args) as (market, store):
        run = Run(task, market, args.runs_dir, progress=progress, snapshot_store=store,
                  factor_batch=batch, library_dir=args.library_dir,
                  research_online=getattr(args, "research_online", False),
                  gpu=getattr(args, "gpu", None), research_cache=getattr(args, "research_cache", None))
        try:
            def notify_frozen(frozen_at):
                # Only the supervisor reads this pipe. A disconnected parent
                # must not turn a durable submission into a failed tool call.
                try:
                    print(json.dumps({"frozen_at": frozen_at}), file=pipe, flush=True)
                except BrokenPipeError:
                    pass

            run.on_frozen = notify_frozen
            if run.gpu:
                def notify_deadline(deadline):
                    try:
                        print(json.dumps({"deadline": deadline}), file=pipe, flush=True)
                    except BrokenPipeError:
                        pass
                run.gpu.on_deadline = notify_deadline
            run.harness = harness
            run.task_instruction = (directory / "instruction.md").read_text()
            run.defer_grading = True
            run.pin_market()
            with prepared_agent(run, args) as (root, cmd, env, workspace):
                # Private anonymous pipe only. Never log the native environment.
                print(json.dumps(dict(argv=cmd, env=env, workspace=str(workspace), stdin_prompt=adapter == "external",
                                      remaining=max(.1, task.timeout_seconds + run.started - time.monotonic()))),
                      file=pipe, flush=True)
                status = sys.stdin.readline().strip() or "agent_exit"
                if status == GRACE_EXPIRED and run.frozen_at is not None:
                    status = record_grace_stop(run)
                totals = []
                raw = root / "agent.log"
                if raw.exists():
                    if adapter == "deepseekharness":
                        with raw.open("rb") as stream:
                            dsh_events(stream, run.report, totals)
                    elif adapter in ("pi", "dataelf"):
                        dialogue = root / "dialogue.jsonl"
                        if dialogue.exists():
                            with dialogue.open("rb") as stream:
                                forward_dialogue(stream, run.report)
                        for path in ([raw] if adapter == "pi" else (root/"jobs").rglob("pi_events.jsonl")):
                            totals.extend(read_pi_log(path, run.report))
                    if not run.final and adapter != "external":
                        reason = terminal_reason(adapter, raw, output_tail(root / "stderr"),
                                                 0 if status == "completed" else 1)
                        if reason:
                            run.record_agent_error(reason)
                usage = sum(totals) if totals and all(type(n) is int and n >= 0 for n in totals) else None
                run.finish(status, usage, usage_source=harness)
        finally:
            run.close()


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        session(sys.__stdout__)
