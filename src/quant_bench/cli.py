import argparse
import json
import os
import sys
import sysconfig
from pathlib import Path
from .progress import TerminalProgress, format_record, print_score_table
from .diagnostics import diagnostic_text
from .agent.launch import execute
from .agent.adapters import ADAPTERS
from .contracts import DataConflict, DataUnavailable, Task
from .data.akshare_skill import OnlineSkill
from .report import summarize_usage
from .runner import Run
from .run_config import ConfigError, configure
from .factor_library import FactorLibrary


def main():
    parser=argparse.ArgumentParser(prog="quant-bench")
    sub=parser.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run")
    run.add_argument("target", nargs="?", help="Harness name or legacy task YAML")
    run.add_argument("--task", type=Path, help="Task YAML (default: four-window factor smoke task)")
    run.add_argument("--config", type=Path, help="Operator settings YAML")
    run.add_argument("--check-config", action="store_true", help="Check the configuration without starting a run")
    run.add_argument("--model", help="Model identifier for the selected harness")
    run.add_argument("--runs-dir",type=Path)
    run.add_argument("--dataelf")
    mcp=sub.add_parser("mcp")
    mcp.add_argument("task",type=Path)
    mcp.add_argument("--runs-dir",type=Path,default=Path("runs"))
    for command in (run, mcp):
        command.add_argument("--skill", default=os.getenv("AKSHARE_SKILL"), help="Additional public market instructions")
        command.add_argument("--factor-batch", default=os.getenv("QUANT_BENCH_FACTOR_BATCH") or None)
        command.add_argument("--library-version")
        command.add_argument("--library-dir", type=Path)
    library = sub.add_parser("library").add_subparsers(dest="operation", required=True)
    publish = library.add_parser("publish", help="Select frozen factors and publish the next reference snapshot")
    publish.add_argument("--batch", required=True)
    publish.add_argument("--library-dir", type=Path)
    show=sub.add_parser("show")
    show.add_argument("run",type=Path)
    summary = sub.add_parser("summarize", help="Summarize scores by task and evaluator, and tokens by usage source")
    summary.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args=parser.parse_args()
    if args.command == "library":
        try:
            receipt = FactorLibrary(args.library_dir).publish(args.batch, OnlineSkill())
        except (ValueError, OSError, DataUnavailable) as exc:
            parser.error(str(exc))
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return
    if args.command=="show":
        result = json.loads((args.run/"result.json").read_text())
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
    if args.command == "run":
        if args.target and args.target not in ADAPTERS:
            if args.task or Path(args.target).suffix.lower() not in {".yaml", ".yml"}:
                parser.error("expected an agent (" + ", ".join(ADAPTERS) + ") or a task YAML")
            args.task = Path(args.target)
        if args.config:
            try:
                configure(args, ADAPTERS)
                if args.check_config:
                    print(format_record("INFO", "配置", f"配置检查通过  {args.agent}  {args.model}  {args.task}"))
                    return
            except (ConfigError, OSError, UnicodeError) as exc:
                parser.exit(2, format_record("ERROR", "配置", diagnostic_text(f"配置错误（{args.config}）：{exc}")) + "\n")
        else:
            if args.check_config:
                parser.error("--check-config requires --config")
            args.agent = args.target if args.target in ADAPTERS else os.getenv("QUANT_BENCH_AGENT") or "dataelf"
            args.runs_dir = args.runs_dir or Path("runs")
            args.dataelf = args.dataelf or os.getenv("DATAELF_BIN", "dataelf")
        if args.agent not in ADAPTERS:
            parser.error(f"unknown QUANT_BENCH_AGENT: {args.agent}")
        default_task = os.getenv("QUANT_BENCH_TASK")
        if args.task is None and default_task:
            args.task = Path(default_task)
        if args.task is None:
            relative = Path("tasks/factor/cn_001_library_smoke.yaml")
            checkout = Path(__file__).resolve().parents[2] / relative
            args.task = checkout if checkout.is_file() else Path(sysconfig.get_path("data")) / "share/quant-bench" / relative
    try:
        with TerminalProgress(sys.stderr) as progress:
            progress.agent = {"pi": "Pi", "dataelf": "DataElf", "deepseekharness": "DeepSeek Harness"}.get(getattr(args, "agent", ""), "MCP")
            _run(args, progress)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception:
        # TerminalProgress has reported the original exception with its stage.
        raise SystemExit(1) from None


def _run(args, progress):
    task = getattr(args, "task_definition", None) or Task.load(args.task)
    bench=Run(task,OnlineSkill(progress=progress),args.runs_dir,progress=progress,
              factor_batch=args.factor_batch, library_dir=args.library_dir, library_version=args.library_version)
    bench.harness = getattr(args, "agent", "mcp")
    stage = "preflight"
    try:
        if progress is not None:
            progress.open_run_log(bench.report.path)
        if args.command == "run" and bench.task.prediction_inputs == "alpha158":
            from .evaluation.alpha158 import vwap
            for period in ("train", "validation", "test"):
                bench.report.notify("partition", period=period)
                vwap(bench.session.partition(period, include_gap=True))
        if bench.research:
            bench.report.notify("image")
            bench.research.resolve_image()
        stage = "research"
        if args.command == "mcp":
            from .research.mcp import serve
            result = serve(bench, skill_file=args.skill)
            bench.report.notify("finished", status=result["status"], submitted=result["submitted"],
                                failure_stage=result.get("failure_stage"), failure_tool=result.get("failure_tool"), error=result.get("error"))
            return
        bench.report.notify("launch")
        status,usage=execute(bench,args,args.skill)
        result=bench.finish(status, usage, usage_source="dataelf_pi" if args.agent == "dataelf" else args.agent)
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
    if result["status"] != "scored":
        raise SystemExit(1)
    if args.command == "run":
        print_score_table(result, sys.stdout)


if __name__=="__main__":
    main()
