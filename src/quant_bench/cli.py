"""Command line entry points for data collection and Harbor experiments."""
import argparse
import json
import sys
from pathlib import Path

from .contracts import DataConflict, DataUnavailable


def _handle_snapshot(args, parser):
    from .data.snapshot.verify import snapshot_info
    from .data.snapshot import materialize_cutoff_view, verify_snapshot

    def log(msg):
        print(f"[snapshot] {msg}", file=sys.stderr, flush=True)

    try:
        if args.snapshot_action == "split-research":
            from quant_bench.collect.corpus import split_research
            print(json.dumps(split_research(args.base, args.output), ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "build":
            from quant_bench.collect.snapshot import build_snapshot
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
                derive_price_limits=not args.no_price_limits,
                with_corpus=args.with_corpus,
                corpus_sources=sources,
                corpus_seeds_path=args.corpus_seeds,
                corpus_max_symbols=args.corpus_max_symbols,
                corpus_cctv_days=args.corpus_cctv_days,
                corpus_fetch_pdfs=args.corpus_fetch_pdfs,
                progress_cb=log,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "verify":
            audit = verify_snapshot(
                args.snapshot,
                check_reconciliation=not args.skip_reconciliation,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "materialize-view":
            audit = materialize_cutoff_view(
                args.snapshot,
                args.output,
                args.cutoff,
                overwrite=args.overwrite,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "update":
            from quant_bench.collect.snapshot import update_snapshot
            audit = update_snapshot(
                base_dir=args.base,
                output_dir=args.output,
                new_end_date=args.end,
                snapshot_id=args.snapshot_id,
                workers=args.workers,
                overwrite=args.overwrite,
                with_corpus=args.with_corpus,
                progress_cb=log,
            )
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return
        if args.snapshot_action == "enrich-corpus":
            from quant_bench.collect.corpus import enrich_snapshot_corpus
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
    papers.add_argument("action", choices=("build", "status", "retry", "screen"))
    papers.add_argument("--root", type=Path, help="Research directory containing arxiv/inventory.csv")
    papers.add_argument("--metadata", type=Path, help="arXiv metadata as JSONL or a ZIP archive for screen")
    papers.add_argument("--keyword", action="append", default=[], help="Title or abstract substring (repeatable)")
    papers.add_argument("--category", action="append", default=[], help="arXiv category (repeatable)")
    papers.add_argument("--start", help="Inclusive first v1 publication date for screen")
    papers.add_argument("--end", help="Inclusive last v1 publication date for screen")
    papers.add_argument("--base", type=Path, help="Existing corpus to preserve other paper sources")
    papers.add_argument("--config", type=Path, default=Path("run.yaml"))
    papers.add_argument("--activate", action="store_true", help="Verify the collected corpus and update research.papers in the configuration")
    collect = sub.add_parser("collect", help="Build a self-contained snapshot from a YAML configuration")
    collect.add_argument("--config", type=Path, required=True)
    run = sub.add_parser("run", help="Run the experiment matrix with Harbor")
    run.add_argument("--config", type=Path, default=Path("run.yaml"))
    attribution = sub.add_parser("factor-returns", help="Report auxiliary net and benchmark returns for a frozen factor")
    attribution.add_argument("--trial", type=Path, required=True)
    attribution.add_argument("--trading-task", type=Path, required=True, help="Portfolio task providing transaction rules")
    grade = sub.add_parser("grade", help="Score the existing submission in a Harbor trial")
    grade.add_argument("--trial", type=Path, required=True)
    snap = sub.add_parser("snapshot", help="Build, verify, update, and materialize local frozen snapshots").add_subparsers(
        dest="snapshot_action", required=True
    )
    snap_build = snap.add_parser("build", help="Collect market data into a versioned local snapshot")
    snap_build.add_argument("--output", type=Path, required=True)
    snap_build.add_argument("--universe", required=True, help="csi300+csi500, sp500, US constituent CSV (symbol,start_date,end_date), or comma-separated symbols")
    snap_build.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    snap_build.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    snap_build.add_argument("--snapshot-id", help="Logical snapshot identifier (default: output basename)")
    snap_build.add_argument("--market", default="cn", choices=("cn", "us"))
    snap_build.add_argument("--workers", type=int, default=1)
    snap_build.add_argument("--no-resume", action="store_true")
    snap_build.add_argument("--overwrite", action="store_true")
    snap_build.add_argument("--no-price-limits", action="store_true")
    snap_build.add_argument("--with-corpus", action="store_true")
    snap_build.add_argument("--corpus-sources", help="Comma-separated research sources to ingest")
    snap_build.add_argument("--corpus-seeds", type=Path, help="YAML file with per-source seed queries")
    snap_build.add_argument("--corpus-max-symbols", type=int)
    snap_build.add_argument("--corpus-cctv-days", type=int, default=30)
    snap_build.add_argument("--corpus-fetch-pdfs", action="store_true")

    snap_verify = snap.add_parser("verify", help="Verify checksums, schemas, financial invariants, and anti-leakage bounds")
    snap_verify.add_argument("--snapshot", type=Path, required=True)
    snap_verify.add_argument("--skip-reconciliation", action="store_true")

    snap_view = snap.add_parser("materialize-view", help="Materialize a physically truncated cutoff view")
    snap_view.add_argument("--snapshot", type=Path, required=True)
    snap_view.add_argument("--output", type=Path, required=True)
    snap_view.add_argument("--cutoff", required=True, help="Inclusive cutoff date YYYY-MM-DD")
    snap_view.add_argument("--overwrite", action="store_true")

    snap_upd = snap.add_parser("update", help="Extend an existing snapshot to a newer end date with historical immutability checks")
    snap_upd.add_argument("--base", type=Path, required=True)
    snap_upd.add_argument("--output", type=Path, required=True)
    snap_upd.add_argument("--end", required=True, help="New end date YYYY-MM-DD")
    snap_upd.add_argument("--snapshot-id")
    snap_upd.add_argument("--workers", type=int, default=1)
    snap_upd.add_argument("--overwrite", action="store_true")
    snap_upd.add_argument("--with-corpus", action="store_true")

    snap_enrich = snap.add_parser("enrich-corpus", help="Incrementally enrich research_corpus.sqlite with arXiv, OpenReview, and multi-year GitHub SWH")
    snap_enrich.add_argument("--snapshot", type=Path, required=True)
    snap_enrich.add_argument("--sources", default="arxiv,openreview,github", help="Comma-separated sources: arxiv,openreview,github")
    snap_enrich.add_argument("--max-arxiv", type=int, default=100)
    snap_enrich.add_argument("--openreview-per-query", type=int, default=25)
    snap_enrich.add_argument("--fetch-pdfs", action="store_true")

    split = snap.add_parser("split-research", help="Split a legacy SQLite corpus into per-type releases")
    split.add_argument("--base", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)

    snap_info = snap.add_parser("info", help="Print snapshot metadata and coverage summary")
    snap_info.add_argument("--snapshot", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "gateway":
        return mcp_server.start(args)
    if args.command == "collect":
        from .collect.snapshot import collect_config
        try:
            print(json.dumps(collect_config(args.config), ensure_ascii=False, indent=2))
        except (ValueError, OSError, DataConflict, DataUnavailable, RuntimeError) as exc:
            parser.exit(2, f"collect failed: {exc}\n")
        return
    if args.command == "papers":
        from quant_bench.collect.papers import run as run_papers
        try:
            run_papers(args)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"papers: {exc}\n")
        return
    if args.command == "snapshot":
        _handle_snapshot(args, parser)
        return
    if args.command == "factor-returns":
        from .evaluation.factor.mining import trial_returns
        print(json.dumps(trial_returns(args.trial, args.trading_task), ensure_ascii=False))
        return
    if args.command == "grade":
        from .grading import grade_trial
        result = grade_trial(args.trial)
        print(json.dumps(result, ensure_ascii=False))
        if result["status"] == "infrastructure_failure":
            raise SystemExit(1)
        return
    if args.command == "run":
        from .harbor.matrix import launch
        try:
            launch(args.config)
        except (ValueError, OSError) as exc:
            parser.exit(2, f"run: {exc}\n")
        return

if __name__ == "__main__":
    main()
