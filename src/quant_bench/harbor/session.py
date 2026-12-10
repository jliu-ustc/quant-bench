"""Per-trial MCP service. Harbor runs the native executable on the other end of the pipe."""
import json
import os
import sys
import time
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

import yaml

from . import load_json, store_json
from .matrix import check_frozen_market, inputs
from ..run_config import resource_root
from ..agent.logs import dsh_events, forward_dialogue, output_tail, read_pi_log, terminal_reason
from ..agent.runtime import ADAPTERS, GRACE_EXPIRED, prepared_agent, record_grace_stop
from ..contracts import DataUnavailable
from ..contracts import Task
from ..progress import TerminalProgress
from ..run_config import configure, configure_data
from ..runner import Run


from contextlib import contextmanager
from ..data.online import MarketDataPool, OnlineSkill, DEFAULT_MARKET_CONCURRENCY
from ..data.snapshot import LocalSnapshotSkill, LocalSnapshotStore


@contextmanager
def open_market_backend(args, *, concurrency=DEFAULT_MARKET_CONCURRENCY, progress=None, single_skill=False):
    online = getattr(args, "online", False) or getattr(args, "data_mode", None) == "online"
    if online:
        if single_skill:
            yield OnlineSkill(progress=progress), None
            return
        with MarketDataPool(concurrency=concurrency, progress=progress) as market:
            yield market, None
        return

    snap_path = getattr(args, "snapshot", None) or os.getenv("QUANT_BENCH_SNAPSHOT_DIR")
    if not snap_path:
        raise DataUnavailable(
            "Local snapshot mode requires --snapshot, QUANT_BENCH_SNAPSHOT_DIR, or snapshot_dir in run.yaml "
            "(never falls back to network; pass --online to explicitly use live AKTools)"
        )
    verify = getattr(args, "verify_snapshot", not getattr(args, "no_verify_snapshot", False))
    corpus = getattr(args, "research_corpus", None)
    if corpus is None and getattr(args, "frozen_research", None) is None:
        corpus = os.getenv("QUANT_BENCH_RESEARCH_CORPUS") or None
    task = getattr(args, "task_definition", None)
    if task is not None and not task.research_sources:
        corpus = {}
    with LocalSnapshotStore(snap_path, verify_hashes=verify, research_corpus=corpus,
                            indices=task.snapshot_indices if task else None) as store:
        market_name = getattr(getattr(args, "task_definition", None), "market", "cn")
        yield LocalSnapshotSkill(store, market=market_name), store


def session(pipe):
    task_path, directory = map(Path, sys.argv[1:3])
    harness, model = sys.argv[3:]
    config = Path(os.getenv("QUANT_BENCH_CONFIG") or Path("run.yaml")).resolve()
    config_dir = Path(os.environ.pop("QB_HARBOR_CONFIG_DIR", config.parent))
    command = json.loads(sys.stdin.readline())
    task, snapshot, group = inputs(directory.parent)
    args = Namespace(config=config, agent=harness, target=harness, task=task_path, task_definition=task, frozen_research=group["research"],
                     runs_dir=directory / "runs", library_dir=Path(os.getenv("QB_HARBOR_FACTOR_LIBRARY", resource_root() / "factor-library")),
                     factor_batch=None, dataelf=None, model=model, command=command, snapshot=None)
    if harness == "external" and command is not None:
        # Existing Harbor matrices can still supply a command directly.
        args.adapter = "external"
        args.external_command = command
        cfg = yaml.safe_load(config.read_text()) if config.exists() else {}
        configure_data(args, cfg, config_dir)
    else:
        configure(args, ADAPTERS, harbor=True, directory=config_dir)
    args.task_definition = task
    args.snapshot = Path(snapshot["path"])
    adapter = args.adapter
    if task.version == 2 and (getattr(args, "data_mode", "") == "online" or args.snapshot is None):
        raise ValueError("Harbor v2 requires a frozen market snapshot")
    with TerminalProgress(sys.stderr) as progress, open_market_backend(args) as (market, store):
        check_frozen_market(store, snapshot)
        run = Run(task, market, args.runs_dir, trial_dir=directory.parent, progress=progress, snapshot_store=store,
                  financials_path=getattr(args, "financials", None),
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
                result = run.finish(status, usage, usage_source=harness)
                receipt = directory / "execution.json"
                metadata = load_json(receipt) if receipt.exists() else {}
                metadata.update(status=result["status"], agent_exit_status=status, harness=harness, model=model, usage=result["usage"],
                                usage_source=result["usage_source"], gpu_usage=result["gpu_usage"],
                                research_budget=result["research_budget"], trial_count=result["trial_count"],
                                python_calls=result.get("python_calls", 0), seconds=result["seconds"])
                for field in ("error", "failure_stage", "failure_tool", "failure_call", "agent_error"):
                    if field in result:
                        metadata[field] = result[field]
                store_json(receipt, metadata)
        finally:
            run.close()


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        session(sys.__stdout__)
