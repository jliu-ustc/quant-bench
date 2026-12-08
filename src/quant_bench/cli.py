import argparse
from contextlib import contextmanager
import json
import os
import sys
import sysconfig
from pathlib import Path
from .progress import TerminalProgress, format_record, print_score_table
from .diagnostics import diagnostic_text
from .agent.launch import execute
from .agent.adapters import ADAPTERS
from .contracts import DataConflict, DataUnavailable, Task, resolve_task_path
from .data.akshare_skill import MarketDataPool, OnlineSkill, DEFAULT_MARKET_CONCURRENCY
from .data.snapshot import LocalSnapshotSkill, LocalSnapshotStore
from .report import summarize_usage
from .harbor import ROOT
from .runner import Run
from .run_config import ConfigError, configure
from .factor_library import FactorLibrary


def _add_data_options(parser):
    parser.add_argument("--research-corpus", type=Path, help="Optional local research corpus SQLite file")
    parser.add_argument("--snapshot", type=Path, help="Local frozen snapshot directory (default: QUANT_BENCH_SNAPSHOT_DIR or run.yaml snapshot_dir)")
    parser.add_argument("--online", action="store_true", help="Explicitly opt in to legacy live AKTools/web mode instead of local frozen snapshot")
    parser.add_argument("--no-verify-snapshot", action="store_true", help="Skip full file SHA-256 verification on snapshot open (manifest digest still checked)")


@contextmanager
def _open_market_backend(args, *, concurrency=DEFAULT_MARKET_CONCURRENCY, progress=None, single_skill=False):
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
    if corpus is None:
        corpus = os.getenv("QUANT_BENCH_RESEARCH_CORPUS") or None
    with LocalSnapshotStore(snap_path, verify_hashes=verify, research_corpus=corpus) as store:
        market_name = getattr(getattr(args, "task_definition", None), "market", "cn")
        yield LocalSnapshotSkill(store, market=market_name), store


def _handle_snapshot(args, parser):
    from .data.builder import build_snapshot, enrich_snapshot_corpus, snapshot_info, update_snapshot
    from .data.snapshot import materialize_cutoff_view, verify_snapshot

    def log(msg):
        print(f"[snapshot] {msg}", file=sys.stderr, flush=True)

    try:
        if args.snapshot_action == "split-research":
            from .data.builder.corpus import split_research
            print(json.dumps(split_research(args.base, args.output), ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "build":
            sources = [s.strip() for s in args.corpus_sources.split(",") if s.strip()] if args.corpus_sources else None
            audit = build_snapshot(
                output_dir=args.output,
                universe_spec=args.universe,
                start_date=args.start,
                end_date=args.end,
                snapshot_id=args.snapshot_id,
                market=args.market,
                workers=args.workers,
                resume=not args.no_resume,
                overwrite=args.overwrite,
                on_reconcile_error=args.on_reconcile_error,
                derive_price_limits=not args.no_price_limits,
                fetch_suspensions=not args.no_suspensions,
                with_qlib=args.with_qlib,
                with_corpus=args.with_corpus,
                corpus_sources=sources,
                corpus_seeds_path=args.corpus_seeds,
                corpus_max_symbols=args.corpus_max_symbols,
                corpus_cctv_days=args.corpus_cctv_days,
                corpus_fetch_pdfs=args.corpus_fetch_pdfs,
                qlib_tag=args.qlib_tag,
                progress_cb=log,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "verify":
            audit = verify_snapshot(
                args.snapshot,
                check_qlib=args.check_qlib,
                check_reconciliation=not args.skip_reconciliation,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "materialize-view":
            audit = materialize_cutoff_view(
                args.snapshot,
                args.output,
                args.cutoff,
                build_qlib=args.with_qlib,
                overwrite=args.overwrite,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "update":
            audit = update_snapshot(
                base_dir=args.base,
                output_dir=args.output,
                new_end_date=args.end,
                snapshot_id=args.snapshot_id,
                workers=args.workers,
                overwrite=args.overwrite,
                on_reconcile_error=args.on_reconcile_error,
                with_qlib=True if args.with_qlib else None,
                with_corpus=args.with_corpus,
                progress_cb=log,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "enrich-corpus":
            srcs = tuple(s.strip() for s in args.sources.split(",") if s.strip())
            res = enrich_snapshot_corpus(
                args.snapshot,
                sources=srcs,
                max_arxiv=args.max_arxiv,
                openreview_per_query=args.openreview_per_query,
                fetch_arxiv_pdfs=args.fetch_pdfs,
                progress_cb=log,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "info":
            print(json.dumps(snapshot_info(args.snapshot), ensure_ascii=False, indent=2))
            return
    except (ValueError, OSError, DataUnavailable, DataConflict) as exc:
        parser.exit(2, f"snapshot {args.snapshot_action} failed: {exc}\n")


def main():
    parser = argparse.ArgumentParser(prog="quant-bench")
    sub = parser.add_subparsers(dest="command", required=True)
    from .research.gateway import mcp_server
    mcp_server.add_arguments(sub.add_parser("gateway", help="Serve standalone research tools without a benchmark"))
    papers = sub.add_parser("papers", help="Build or inspect the offline arXiv corpus")
    papers.add_argument("action", choices=("build", "status", "retry"))
    papers.add_argument("--root", type=Path, help="Research directory containing arxiv/inventory.csv")
    papers.add_argument("--base", type=Path, help="Existing corpus to preserve other paper sources")
    papers.add_argument("--config", type=Path, default=Path("run.yaml"))
    papers.add_argument("--activate", action="store_true", help="Run the full Docker regression before switching the operator YAML")
    run = sub.add_parser("run")
    run.add_argument("target", nargs="?", help="Harness name or legacy task YAML")
    run.add_argument("--task", type=Path, help="Task YAML (default: v2 CN factor task)")
    run.add_argument("--config", type=Path, help="Operator settings YAML")
    run.add_argument("--check-config", action="store_true", help="Check the configuration without starting a run")
    run.add_argument("--model", help="Model identifier for the selected harness")
    run.add_argument("--runs-dir", type=Path)
    run.add_argument("--dataelf")
    mcp = sub.add_parser("mcp")
    mcp.add_argument("task", type=Path)
    mcp.add_argument("--config", type=Path, help="Load snapshot and research paths from YAML")
    mcp.add_argument("--runs-dir", type=Path, default=Path("runs"))
    for command in (run, mcp):
        command.add_argument("--research-online", action="store_true", help="Allow external document lookup without changing the frozen market")
        command.add_argument("--research-cache", type=Path, help="Optional persistent SQLite research cache")
        command.add_argument("--instruction-file", type=Path, help="Complete public task instruction supplied by the orchestrator")
        command.add_argument("--factor-batch", default=os.getenv("QUANT_BENCH_FACTOR_BATCH") or None)
        command.add_argument("--library-version")
        command.add_argument("--library-dir", type=Path)
        command.add_argument("--freeze-only", action="store_true", help="Freeze submissions for a separate verifier")
        command.add_argument("--pin-market", action="store_true", help="Archive exact market responses for repeatable grading")
        _add_data_options(command)

    grade = sub.add_parser("grade", help="Grade a trusted frozen run without invoking an agent")
    grade.add_argument("--task", type=Path, required=True)
    grade.add_argument("--frozen-run", type=Path, required=True)
    grade.add_argument("--output", type=Path, required=True)
    _add_data_options(grade)

    harbor = sub.add_parser("harbor", help="Run QuantBench tasks with Harbor").add_subparsers(dest="action", required=True)
    managed = harbor.add_parser("run", help="Run a named run.yaml profile on a Harbor task or matrix")
    managed.add_argument("profile", nargs="?", help="Defaults to the selected YAML harness")
    managed.add_argument("--config", type=Path, default=Path(os.getenv("QUANT_BENCH_CONFIG") or ROOT/"run.yaml"))
    managed.add_argument("--matrix", type=Path, help="Reuse the task list and replace the agent list")
    managed.add_argument("--job-name", required=True)
    managed.add_argument("--jobs-dir", type=Path)
    managed.add_argument("--model")
    for command in (run, managed):
        command.add_argument("--fixed", action="store_true", help="Use original single-run dates and scoring")
    prepare = harbor.add_parser("prepare", help="Generate one Harbor package per task ID")
    for command in (prepare, run, mcp):
        command.add_argument("--skill", default=os.getenv("AKSHARE_SKILL"), help="Additional public market instructions")
    report = harbor.add_parser("summarize", help="Summarize every started trial of a Harbor job")
    report.add_argument("job", type=Path)
    report.add_argument("--format", choices=("table", "json"), help="Defaults to table in a terminal, JSON when redirected")

    library = sub.add_parser("library").add_subparsers(dest="operation", required=True)
    publish = library.add_parser("publish", help="Select frozen factors and publish the next reference snapshot")
    publish.add_argument("--batch", required=True)
    publish.add_argument("--library-dir", type=Path)
    _add_data_options(publish)
    migrate = library.add_parser("migrate", help="Export complete snapshots from older library layouts")
    migrate.add_argument("--library-dir", type=Path)

    snap = sub.add_parser("snapshot", help="Build, verify, update, and materialize local frozen snapshots").add_subparsers(
        dest="snapshot_action", required=True
    )
    snap_build = snap.add_parser("build", help="Build a versioned frozen snapshot offline")
    snap_build.add_argument("--output", type=Path, required=True)
    snap_build.add_argument("--universe", required=True, help="csi300, csi500, csi300+csi500, task YAML, symbol file, or comma-separated symbols")
    snap_build.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    snap_build.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    snap_build.add_argument("--snapshot-id", help="Logical snapshot identifier (default: output basename)")
    snap_build.add_argument("--market", default="cn", choices=("cn", "us"))
    snap_build.add_argument("--workers", type=int, default=4)
    snap_build.add_argument("--no-resume", action="store_true")
    snap_build.add_argument("--overwrite", action="store_true")
    snap_build.add_argument("--on-reconcile-error", choices=("raise", "quarantine"), default="raise")
    snap_build.add_argument("--no-price-limits", action="store_true")
    snap_build.add_argument("--no-suspensions", action="store_true")
    snap_build.add_argument("--with-qlib", action="store_true")
    snap_build.add_argument("--with-corpus", action="store_true")
    snap_build.add_argument("--corpus-sources", help="Comma-separated research sources to ingest")
    snap_build.add_argument("--corpus-seeds", type=Path, help="YAML file with per-source seed queries")
    snap_build.add_argument("--corpus-max-symbols", type=int)
    snap_build.add_argument("--corpus-cctv-days", type=int, default=30)
    snap_build.add_argument("--corpus-fetch-pdfs", action="store_true")
    snap_build.add_argument("--qlib-tag", help="Pin a specific chenditc/investment_data release tag")

    snap_verify = snap.add_parser("verify", help="Verify checksums, schemas, financial invariants, and anti-leakage bounds")
    snap_verify.add_argument("--snapshot", type=Path, required=True)
    snap_verify.add_argument("--check-qlib", action="store_true")
    snap_verify.add_argument("--skip-reconciliation", action="store_true")

    snap_view = snap.add_parser("materialize-view", help="Materialize a physically truncated cutoff view")
    snap_view.add_argument("--snapshot", type=Path, required=True)
    snap_view.add_argument("--output", type=Path, required=True)
    snap_view.add_argument("--cutoff", required=True, help="Inclusive cutoff date YYYY-MM-DD")
    snap_view.add_argument("--with-qlib", action="store_true")
    snap_view.add_argument("--overwrite", action="store_true")

    snap_upd = snap.add_parser("update", help="Extend an existing snapshot to a newer end date with historical immutability checks")
    snap_upd.add_argument("--base", type=Path, required=True)
    snap_upd.add_argument("--output", type=Path, required=True)
    snap_upd.add_argument("--end", required=True, help="New end date YYYY-MM-DD")
    snap_upd.add_argument("--snapshot-id")
    snap_upd.add_argument("--workers", type=int, default=4)
    snap_upd.add_argument("--overwrite", action="store_true")
    snap_upd.add_argument("--on-reconcile-error", choices=("raise", "quarantine"), default="raise")
    snap_upd.add_argument("--with-qlib", action="store_true")
    snap_upd.add_argument("--with-corpus", action="store_true")

    snap_enrich = snap.add_parser("enrich-corpus", help="Incrementally enrich research_corpus.sqlite with arXiv, OpenReview, and multi-year GitHub SWH")
    snap_enrich.add_argument("--snapshot", type=Path, required=True)
    snap_enrich.add_argument("--sources", default="arxiv,openreview,github", help="Comma-separated sources: arxiv,openreview,github")
    snap_enrich.add_argument("--max-arxiv", type=int, default=400)
    snap_enrich.add_argument("--openreview-per-query", type=int, default=25)
    snap_enrich.add_argument("--fetch-pdfs", action="store_true")

    split = snap.add_parser("split-research", help="Split a legacy SQLite corpus into per-type releases")
    split.add_argument("--base", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)

    snap_info = snap.add_parser("info", help="Print snapshot metadata and coverage summary")
    snap_info.add_argument("--snapshot", type=Path, required=True)

    show = sub.add_parser("show")
    show.add_argument("run", type=Path)
    summary = sub.add_parser("summarize", help="Summarize scores by task and evaluator, and tokens by usage source")
    summary.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    if args.command == "gateway":
        return mcp_server.start(args)
    if args.command == "papers":
        from .data.builder.paper_library import run as run_papers
        try:
            run_papers(args)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"papers: {exc}\n")
        return
    if args.command == "snapshot":
        _handle_snapshot(args, parser)
        return
    if args.command == "harbor":
        if args.action == "run":
            from .harbor.profiles import launch_profile
            try:
                launch_profile(args)
            except (ConfigError, OSError, ValueError) as exc:
                parser.error(diagnostic_text(exc))
        elif args.action == "prepare":
            from .harbor.tasks import generate
            generate(skill_file=args.skill)
        else:
            from .harbor.summary import print_job_scores, summarize
            if args.format == "table" or (args.format is None and sys.stdout.isatty()):
                print_job_scores(args.job, sys.stdout)
            else:
                print(json.dumps(summarize(args.job), ensure_ascii=False, indent=2))
        return
    if args.command == "grade":
        from .grading import grade_run, load_grading_task
        args.task_definition = load_grading_task(args.task, args.frozen_run)
        with _open_market_backend(args) as (market, store):
            result = grade_run(args.task_definition, args.frozen_run, args.output, market, snapshot_store=store)
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.command == "library":
        try:
            store = FactorLibrary(args.library_dir)
            if args.operation == "migrate":
                receipt = store.migrate()
            else:
                with _open_market_backend(args, single_skill=True) as (skill, _snap):
                    receipt = store.publish(args.batch, skill)
        except (ValueError, OSError, DataUnavailable) as exc:
            parser.error(str(exc))
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return
    if args.command == "show":
        result = json.loads((args.run / "result.json").read_text())
        if result.get("publication"):
            path = Path(result["publication"])
            catalog = path.parents[2] / "catalog.json"
            if catalog.exists() and result["factor_batch"] in json.loads(catalog.read_text())["published"]:
                result["admission_decision"] = json.loads(path.read_text())["decisions"].get(args.run.resolve().name)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.command == "summarize":
        try:
            usage_summary = summarize_usage(args.runs_dir, include_scores=True)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(usage_summary, ensure_ascii=False, indent=2, sort_keys=True))
        return
    if args.command == "mcp" and args.config:
        try:
            configure(args, ADAPTERS)
        except (ValueError, OSError, UnicodeError) as exc:
            parser.error(str(exc))
    if args.command == "run":
        if args.target and Path(args.target).suffix.lower() in {".yaml", ".yml"}:
            if args.task:
                parser.error("supply the task only once")
            args.task, args.target = Path(args.target), None
        requested = args.target or os.getenv("QUANT_BENCH_AGENT")
        if not args.config and requested and requested not in ADAPTERS:
            args.config = Path(os.getenv("QUANT_BENCH_CONFIG") or ROOT/"run.yaml")
        if args.config:
            try:
                configure(args, ADAPTERS)
                if args.check_config:
                    from .walk_forward import expand
                    count = len(expand(args.task_definition, fixed=args.fixed))
                    limit = f"  max_tokens={args.max_tokens}" if args.max_tokens is not None else ""
                    print(format_record("INFO", "配置", f"配置检查通过  {args.agent}  {args.model}{limit}  {args.task}  runs={count}"))
                    return
            except (ConfigError, OSError, UnicodeError) as exc:
                parser.exit(2, format_record("ERROR", "配置", diagnostic_text(f"配置错误（{args.config}）：{exc}")) + "\n")
        else:
            if args.check_config:
                parser.error("--check-config requires --config")
            args.agent = requested or "dataelf"
            args.adapter = args.agent
            args.runs_dir = args.runs_dir or Path("runs")
            args.dataelf = args.dataelf or os.getenv("DATAELF_BIN", "dataelf")
        default_task = os.getenv("QUANT_BENCH_TASK")
        if args.task is None and default_task:
            args.task = Path(default_task)
        if args.task is None:
            relative = Path("examples/factor/cn_daily_001.yaml")
            checkout = Path(__file__).resolve().parents[2] / relative
            args.task = checkout if checkout.is_file() else Path(sysconfig.get_path("data")) / "share/quant-bench" / relative
    try:
        with TerminalProgress(sys.stderr) as progress:
            progress.agent = {"pi": "Pi", "dataelf": "DataElf", "deepseekharness": "DeepSeek Harness"}.get(getattr(args, "agent", ""), getattr(args, "agent", "MCP"))
            _run(args, progress)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception:
        # TerminalProgress has reported the original exception with its stage.
        raise SystemExit(1) from None


def _run(args, progress):
    task = getattr(args, "task_definition", None) or Task.load(args.task)
    args.task_definition = task
    if task.market == "us" and (getattr(args, "online", False) or getattr(args, "data_mode", None) == "online"):
        raise ValueError("US tasks require a local US snapshot")
    concurrency = getattr(args, "market_data_concurrency", DEFAULT_MARKET_CONCURRENCY)
    from .walk_forward import aggregate, expand
    tasks = expand(task, fixed=args.command != "run" or getattr(args, "fixed", False))
    if len(tasks) > 1 and getattr(args, "instruction_file", None):
        raise ValueError("A complete instruction file applies to one task only. Use a per-fold YAML or --fixed.")
    with _open_market_backend(args, concurrency=concurrency, progress=progress) as (market, store):
        if len(tasks) == 1:
            return _run_task(args, progress, task, market, snapshot_store=store)
        import tempfile
        from .harbor import store_json
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="wfo-", dir=args.runs_dir))
        rows = []
        for fold in tasks:
            options = argparse.Namespace(**vars(args))
            options.wfo_group = True
            options.task_definition = fold
            options.runs_dir = directory
            row = _run_task(options, progress, fold, market, snapshot_store=store)
            rows.append(row)
            store_json(directory / "walk-forward.json", dict(trials=rows, walk_forward=aggregate(rows)))
        if args.freeze_only:
            if any(r["status"] != "frozen" for r in rows):
                raise SystemExit(1)
            return
        summary = aggregate(rows)[0]
        print(f"WFO · {task.id} · {task.primary_metric} · {summary['quarters']} · 汇总分 {summary['score']} · {directory}")
        if summary["score"] is None:
            raise SystemExit(1)


def _run_task(args, progress, task, market, *, snapshot_store=None):
    bench = Run(
        task,
        market,
        args.runs_dir,
        progress=progress,
        factor_batch=args.factor_batch,
        library_dir=args.library_dir,
        library_version=args.library_version,
        snapshot_store=snapshot_store,
        research_online=getattr(args, "research_online", False),
        gpu=getattr(args, "gpu", None), research_cache=getattr(args, "research_cache", None),
    )
    bench.defer_grading = getattr(args, "freeze_only", False)
    if bench.defer_grading or getattr(args, "pin_market", False):
        bench.pin_market()
    instruction_file = getattr(args, "instruction_file", None)
    if (instruction_file is None and not args.skill
            and resolve_task_path(args.task).resolve().parent in (ROOT / "tasks" / task.kind, ROOT / "examples" / task.kind)):
        packages = ROOT / "harbor" / "tasks"
        package = (packages / task.id).resolve()
        if package.parent == packages and (package / "instruction.md").is_file():
            if task.walk_forward_fold:
                from .harbor import task_source
                if Task.load(task_source(task.id)).model_dump() != task.model_dump():
                    raise ValueError("Stale WFO task package. Run quant-bench harbor prepare.")
            instruction_file = package / "instruction.md"
    if instruction_file is not None:
        bench.task_instruction = instruction_file.read_text(encoding="utf-8")
    bench.harness = getattr(args, "agent", "mcp")
    stage = "preflight"
    try:
        if args.command == "run" and not bench.defer_grading and bench.task.feature_library and bench.task.feature_library.needs_vwap:
            from .evaluation.alpha158 import vwap
            for period in ("train", "validation", "test"):
                bench.report.notify("partition", period=period)
                vwap(bench.session.partition(period, include_gap=True))
        if bench.research:
            bench.report.notify("image")
            bench.research.resolve_image()
        stage = "research"
        if args.command == "mcp":
            from .research.gateway.mcp_server import serve
            result = serve(bench, skill_file=args.skill)
            bench.report.notify("finished", status=result["status"], submitted=result["submitted"],
                                failure_stage=result.get("failure_stage"), failure_tool=result.get("failure_tool"), error=result.get("error"))
            return
        bench.report.notify("launch")
        status, usage = execute(bench, args, args.skill)
        result = bench.finish(status, usage, usage_source="dataelf_pi" if args.agent == "dataelf" else args.agent)
    except DataUnavailable as exc:
        bench.failure_stage = stage
        if isinstance(exc, DataConflict):
            bench.conflict = str(exc)
        else:
            bench.missing = str(exc)
        result = bench.finish("data_unavailable")
    except Exception as exc:
        if bench.final is None:
            result = {"task_id": bench.task.id, "evaluator": bench.task.evaluator_version,
                      "harness": bench.harness, "adjustment": bench.task.model_dump(mode="json")["adjustment"],
                      "status": "infrastructure_failure", "error": diagnostic_text(f"{type(exc).__name__}: {exc}"),
                      "failure_stage": stage, "scoring_status": "not_started", "submitted": False}
            bench.report.write("result.json", result)
        else:
            bench.record_agent_error(f"{type(exc).__name__}: {exc}")
            result = bench.finish("agent_error")
    finally:
        bench.close()
    bench.report.notify("finished", status=result["status"], submitted=result["submitted"],
                        failure_stage=result.get("failure_stage"), failure_tool=result.get("failure_tool"), error=result.get("error"),
                        agent_error=result.get("agent_error"))
    if getattr(args, "wfo_group", False):
        if result["status"] == "scored":
            print_score_table(result, sys.stdout, log_path=bench.report.log_path, run_path=bench.report.path)
        return dict(result, harness=args.agent, model=args.model, run=bench.report.path.name)
    if bench.defer_grading and result["status"] == "frozen":
        return
    if result["status"] != "scored":
        raise SystemExit(1)
    if args.command == "run":
        print_score_table(result, sys.stdout, log_path=bench.report.log_path, run_path=bench.report.path)


if __name__ == "__main__":
    main()
