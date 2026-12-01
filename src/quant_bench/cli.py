import argparse
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from .progress import TerminalProgress
from .agent.dataelf import execute
from .contracts import DataConflict, DataUnavailable, Task
from .data.akshare_skill import OnlineSkill
from .report import summarize_usage
from .runner import Run


def main():
    parser=argparse.ArgumentParser(prog="quant-bench")
    sub=parser.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run")
    run.add_argument("task",type=Path)
    run.add_argument("--runs-dir",type=Path,default=Path("runs"))
    run.add_argument("--dataelf",default=os.getenv("DATAELF_BIN","dataelf"))
    run.add_argument("--skill",default=os.getenv("AKSHARE_SKILL", str(Path(__file__).parent/"agent/skills/akshare-data/SKILL.md")))
    mcp=sub.add_parser("mcp")
    mcp.add_argument("task",type=Path)
    mcp.add_argument("--runs-dir",type=Path,default=Path("runs"))
    show=sub.add_parser("show")
    show.add_argument("run",type=Path)
    summary = sub.add_parser("summarize", help="Summarize scores by task and evaluator, and tokens by usage source")
    summary.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args=parser.parse_args()
    if args.command=="show":
        print((args.run/"result.json").read_text())
        return
    if args.command == "summarize":
        try:
            usage_summary = summarize_usage(args.runs_dir, include_scores=True)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(usage_summary, ensure_ascii=False, indent=2, sort_keys=True))
        return
    with TerminalProgress(sys.stderr) if args.command == "run" else nullcontext() as progress:
        _run(args, progress)


def _run(args, progress):
    bench=Run(Task.load(args.task),OnlineSkill(progress=progress),args.runs_dir,progress=progress)
    stage = "preflight"
    try:
        if progress is not None:
            progress.open_run_log(bench.report.path)
        print(bench.report.path, file=sys.stderr if args.command == "mcp" else sys.stdout, flush=True)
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
            serve(bench)
            return
        bench.report.notify("launch")
        status,usage=execute(bench,args.dataelf,args.skill)
        result=bench.finish(status, usage, usage_source="dataelf_pi")
    except DataUnavailable as exc:
        bench.failure_stage = stage
        if isinstance(exc, DataConflict):
            bench.conflict = str(exc)
        else:
            bench.missing = str(exc)
        result = bench.finish("data_unavailable")
        if args.command == "mcp":
            print(result["error"], file=sys.stderr)
            raise SystemExit(1)
    except Exception as exc:
        # A driver failure must not erase an already accepted submission.
        failure = {"task_id": bench.task.id, "evaluator": bench.task.evaluator_version,
                   "adjustment": bench.task.model_dump(mode="json")["adjustment"], "status": "infrastructure_failure",
                   "error": type(exc).__name__, "failure_stage": stage, "scoring_status": "not_started",
                   "submitted": bench.final is not None}
        if bench.final is not None:
            failure["final"] = "submissions/final.json"
        if bench.result is None:
            bench.report.write("result.json", failure)
        raise
    finally:
        bench.close()
    bench.report.notify("finished", status=result["status"], submitted=result["submitted"], failure_stage=result.get("failure_stage"))
    print(json.dumps(result,ensure_ascii=False))
    if result["status"]!="scored":
        raise SystemExit(1)


if __name__=="__main__":
    main()
