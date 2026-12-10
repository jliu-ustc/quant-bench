"""Standalone & embeddable MCP Server wrapping the PIT-audited Research & Market Gateway."""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from contextvars import ContextVar
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent

from quant_bench.contracts import DataUnavailable
from quant_bench.data.online import research_guidance
from .config import AuditRejection, DEFAULT_SOURCES, GatewayConfig
from .pipeline import ResearchGateway
from ..protocol import instructions


def build_gateway_instructions(config: GatewayConfig) -> str:
    lines = [
        "QuantBench PIT-Audited Research & Market Gateway",
        f"Default market: {config.market} ({config.tz.key}) | Allowed markets: {', '.join(config.effective_allowed_markets)}",
        f"Research deadline (decision date): {config.research_deadline.isoformat()}",
        f"Enabled research sources: {', '.join(config.allowed_sources)}",
        f"Cache mode: {config.cache_mode}",
        "All research and market requests are strictly audited for Point-in-Time (PIT) compliance.",
        "Only data verifiably available before the decision day is visible; future or forbidden requests are rejected.",
    ]
    if config.financials_path and "financial_statements" in config.allowed_sources:
        lines.append("Use get_financial_statements for local as-filed financial statements.")
    if set(config.allowed_sources) - {"financial_statements"}:
        lines.append("Use the enabled search tools, then read_document with the returned result_id. "
                     "Choose part='fulltext' for available paper or filing text.")
    equity_sources = [s for s in config.allowed_sources if s in ("akshare_news", "akshare_reports")]
    if equity_sources:
        lines.append(research_guidance(equity_sources, config.tz.key))
    if config.enable_market_tools:
        lines.append("Use get_market_bars with hfq or raw prices. Use next_offset for pagination. "
                     "Summaries, aggregates and custom computations use all rows behind a result_id.")
    return "\n".join(lines)


def _error_result(tool_name: str, exc: Exception) -> CallToolResult:
    if isinstance(exc, AuditRejection):
        payload = {"error": True, **exc.to_dict()}
        text = json.dumps(payload, ensure_ascii=False)
    else:
        text = f"Error executing tool {tool_name}: {exc}"
    return CallToolResult(is_error=True, content=[TextContent(type="text", text=text)])


connection_id = ContextVar("mcp_connection_id", default="stdio")


def build_research_mcp_server(gateway: ResearchGateway, *, run=None, on_freeze=None, skill_file=None) -> MCPServer:
    """Build one server. A benchmark adds the task contract, budget and grading operations."""
    tools = gateway.tools()
    if run is None:
        guidance = build_gateway_instructions(gateway.config)
    else:
        guidance = getattr(run, "task_instruction", None) or instructions(run.task, skill_file=skill_file)
    if getattr(run, "gpu", None):
        guidance = ("GPU training is optional. Submit a /work-relative directory with train.py. "
                    "Use QB_TRAIN_DIR for the same training files, QB_OUTPUT_DIR for outputs, QB_SEED for the seed. "
                    "No network. Only active waits in queue pause the research clock. Scoring is CPU-only. "
                    "GPU limits: " + json.dumps(run.gpu.limits) + "\n"
                    + run.gpu.cfg.get("runtime_note", "") + "\n\n" + guidance)
    server = MCPServer("quant-bench" if run else "quant-bench-research", instructions=guidance)

    async def dispatch(ctx, name, args, request_id, *, client_tokens=None):
        if run is None:
            try:
                return await asyncio.to_thread(tools[name], **args)
            except (ValueError, KeyError, TypeError, DataUnavailable, TimeoutError) as exc:
                return _error_result(name, exc)
        key = "client:" + request_id if request_id is not None else f"mcp:{connection_id.get()}:{ctx.request_id}"

        def log(kind, text):
            if getattr(run, "harness", None) == "mcp":
                run.report.notify("agent_io", kind=kind, name=name, id=key, text=text)

        log("call", json.dumps(args, ensure_ascii=False))
        try:
            result = await asyncio.to_thread(run.dispatch, name, args, key, client_tokens=client_tokens)
        except (ValueError, KeyError, TypeError, DataUnavailable, TimeoutError) as exc:
            log("error", str(exc))
            return _error_result(name, exc)
        log("result", json.dumps(result, ensure_ascii=False))
        return result

    if "search_papers" in tools:
        @server.tool()
        async def search_papers(
            ctx: Context, query: str, source: str = "all", as_of: str | None = None, offset:
            int = 0, request_id: str | None = None,
        ) -> dict:
            """Search enabled paper sources for versions available before the decision day."""
            return await dispatch(ctx, "search_papers", dict(
                query=query, source=source, as_of=as_of, offset=offset,
            ), request_id)

    if "search_news" in tools:
        @server.tool()
        async def search_news(
            ctx: Context, query: str = "", source: str = "cninfo_announcements",
            as_of: str | None = None, start_date: str | None = None, offset: int = 0,
            request_id: str | None = None, symbol: str | None = None,
        ) -> dict:
            """For akshare_news or akshare_reports, use query for keywords and symbol for an optional stock.
            Supply either or both. Without symbol, search authorized local documents only.
            With symbol alone, return recent items. Online equity searches require symbol.
            Other sources use their source-specific query format."""
            return await dispatch(ctx, "search_news", dict(
                query=query, source=source, as_of=as_of, start_date=start_date, offset=offset, symbol=symbol,
            ), request_id)

    if "browse_code" in tools:
        @server.tool()
        async def browse_code(
            ctx: Context, repo: str, path: str = "", as_of: str | None = None, request_id: str
            | None = None,
        ) -> dict:
            """Read repository contents pinned to a historical revision."""
            return await dispatch(ctx, "browse_code", dict(
                repo=repo, path=path, as_of=as_of,
            ), request_id)

    if "read_document" in tools:
        @server.tool()
        async def read_document(
            ctx: Context, result_id: str, offset: int = 0, part: str = "text", as_of: str |
            None = None, request_id: str | None = None,
        ) -> dict:
            """Read a page of text or fulltext from a returned document version."""
            return await dispatch(ctx, "read_document", dict(
                result_id=result_id, offset=offset, part=part, as_of=as_of,
            ), request_id)

    if "get_financial_statements" in tools:
        @server.tool()
        async def get_financial_statements(
            ctx: Context, symbol: str, as_of: str | None = None, report_period: str | None = None,
            statement_type: str | None = None, offset: int = 0, limit: int = 30, request_id: str | None = None,
        ) -> dict:
            """Read filings public before the decision day. Dates use YYYY-MM-DD. Omit report_period for the latest visible period. Select income, balancesheet, cashflow, comprehensive_income or document. Items link to filing metadata via report_index. Follow next_offset."""
            return await dispatch(ctx, "get_financial_statements", dict(symbol=symbol, as_of=as_of,
                report_period=report_period, statement_type=statement_type, offset=offset, limit=limit), request_id)

    if "get_market_bars" in tools:
        @server.tool()
        async def get_market_bars(
            ctx: Context, symbol: str, start: str, end: str, price_mode: str | None = None,
            columns: list[str] | None = None, offset: int = 0, limit: int | None = None,
            as_of: str | None = None, market: str | None = None, request_id: str | None = None,
        ) -> dict:
            """Query daily bars in YYYY-MM-DD format. Omit price_mode to use the configured adjustment. Follow next_offset for more rows."""
            return await dispatch(ctx, "get_market_bars", dict(
                symbol=symbol, start=start, end=end, price_mode=price_mode, columns=columns,
                offset=offset, limit=limit, as_of=as_of, market=market,
            ), request_id)

    if "summarize_market_bars" in tools:
        @server.tool()
        async def summarize_market_bars(
            ctx: Context, result_id: str, request_id: str | None = None,
        ) -> dict:
            """Summarize a complete market result across all pages."""
            return await dispatch(ctx, "summarize_market_bars", dict(
                result_id=result_id,
            ), request_id)

    if "aggregate_result" in tools:
        @server.tool()
        async def aggregate_result(
            ctx: Context, result_id: str, column: str, operation: str, request_id: str | None
            = None,
        ) -> dict:
            """Compute mean, min, max, std, count or sum over all rows of a requested column."""
            return await dispatch(ctx, "aggregate_result", dict(
                result_id=result_id, column=column, operation=operation,
            ), request_id)

    if "compute_result" in tools:
        @server.tool()
        async def compute_result(
            ctx: Context, result_id: str, source: str, request_id: str | None = None,
        ) -> dict:
            """Run a restricted Python function compute(rows) on every row of a market result, including dates and requested columns."""
            return await dispatch(ctx, "compute_result", dict(
                result_id=result_id, source=source,
            ), request_id)

    if "get_universe_members" in tools:
        @server.tool()
        async def get_universe_members(
            ctx: Context, universe: str, as_of: str | None = None, market: str | None = None,
            request_id: str | None = None,
        ) -> dict:
            """Return historical index members within the allowed stock universe."""
            return await dispatch(ctx, "get_universe_members", dict(
                universe=universe, as_of=as_of, market=market,
            ), request_id)

    if "get_trading_calendar" in tools:
        @server.tool()
        async def get_trading_calendar(
            ctx: Context, start: str, end: str, as_of: str | None = None, market: str | None =
            None, request_id: str | None = None,
        ) -> dict:
            """Return trading days within the permitted period."""
            return await dispatch(ctx, "get_trading_calendar", dict(
                start=start, end=end, as_of=as_of, market=market,
            ), request_id)

    if "get_symbol_meta" in tools:
        @server.tool()
        async def get_symbol_meta(
            ctx: Context, symbols: str | list[str], as_of: str | None = None, market: str |
            None = None, request_id: str | None = None,
        ) -> dict:
            """Read point-in-time metadata for allowed stocks."""
            return await dispatch(ctx, "get_symbol_meta", dict(
                symbols=symbols, as_of=as_of, market=market,
            ), request_id)

    if run is None:
        return server

    if run.task.reference_library or (run.task.version == 2 and run.task.feature_library):
        @server.tool()
        async def list_reference_factors(ctx: Context, offset: int = 0, limit: int = 20,
                                         request_id: str | None = None) -> dict:
            """List formulas in this run's fixed reference library. Pagination starts at zero."""
            return await dispatch(ctx, "list_reference_factors", dict(offset=offset, limit=limit), request_id)

    if getattr(run, "gpu", None):
        @server.tool()
        async def submit_gpu_job(bundle_dir: str, ctx: Context, seed: int = 1207, request_id: str | None = None) -> dict:
            """Submit train.py and adjacent files from a directory relative to /work. Returns job_id."""
            return await dispatch(ctx, "submit_gpu_job", dict(bundle_dir=bundle_dir, seed=seed), request_id)

        @server.tool()
        async def get_gpu_job(job_id: str, ctx: Context, request_id: str | None = None) -> dict:
            """Return status, training log, remaining budget and local output_dir after success."""
            return await dispatch(ctx, "get_gpu_job", dict(job_id=job_id), request_id)

        @server.tool()
        async def wait_gpu_job(job_id: str, ctx: Context, seconds: int = 20, request_id: str | None = None) -> dict:
            """Wait 1..60 seconds. Only time waiting in the queue can pause the research clock."""
            return await dispatch(ctx, "wait_gpu_job", dict(job_id=job_id, seconds=seconds), request_id)

        @server.tool()
        async def cancel_gpu_job(job_id: str, ctx: Context, request_id: str | None = None) -> dict:
            """Cancel an active GPU job in this research session."""
            return await dispatch(ctx, "cancel_gpu_job", dict(job_id=job_id), request_id)

    if run.research:
        @server.tool()
        async def run_python(source: str, ctx: Context, request_id: str | None = None) -> dict:
            """Run Python in this task's private training container."""
            return await dispatch(ctx, "run_python", {"source": source}, request_id)

    if run.task.bundled:
        if run.task.diagnosis and "factor" in (run.task.diagnosis_trials or ()):
            @server.tool()
            async def trial(ctx: Context, stage: str = "full", bundle_dir: str | None = None,
                            source: str | None = None, request_id: str | None = None) -> dict:
                """Check an enabled diagnosis stage. Supply source for a factor or bundle_dir for code."""
                args = {k: v for k, v in dict(stage=stage, source=source, bundle_dir=bundle_dir).items() if v is not None}
                return await dispatch(ctx, "trial", args, request_id)
        else:
            @server.tool()
            async def trial(bundle_dir: str, ctx: Context, stage: str = "full", request_id: str | None = None) -> dict:
                """Validate a /work-relative bundle. The task specifies which stages are available."""
                return await dispatch(ctx, "trial", {"bundle_dir": bundle_dir, "stage": stage}, request_id)

        @server.tool()
        async def submit_final(ctx: Context, bundle_dir: str | None = None, candidate: int | None = None,
                               request_id: str | None = None) -> dict:
            """Freeze a directory directly, or one successful full trial."""
            return await freeze(ctx, {k:v for k,v in dict(bundle_dir=bundle_dir, candidate=candidate).items()
                                     if v is not None}, request_id)
    else:
        @server.tool()
        async def trial(source: str, ctx: Context, request_id: str | None = None) -> dict:
            """Validate a factor expression or portfolio weights function."""
            return await dispatch(ctx, "trial", {"source": source}, request_id)

        @server.tool()
        async def submit_final(ctx: Context, source: str | None = None, candidate: int | None = None,
                               request_id: str | None = None) -> dict:
            """Freeze a submission or one previous candidate."""
            args = {k: v for k, v in dict(source=source, candidate=candidate).items() if v is not None}
            return await freeze(ctx, args, request_id)

    async def freeze(ctx, args, request_id):
        # The host receives provider usage; the model only supplies a candidate.
        meta = ctx.request_context.meta or {}
        tokens = meta.get("quant-bench/total_tokens")
        receipt = await dispatch(ctx, "submit_final", args, request_id,
                                 client_tokens=tokens)
        if on_freeze and not isinstance(receipt, CallToolResult):
            await on_freeze()
        return receipt

    return server


def build_server(run, *, on_freeze=None, skill_file=None):
    return build_research_mcp_server(run.gateway, run=run, on_freeze=on_freeze, skill_file=skill_file)


def serve(run, *, skill_file=None):
    final_score = None

    async def score():
        nonlocal final_score
        if final_score is None:
            final_score = asyncio.create_task(asyncio.to_thread(run.finish,"completed"))
        # A stdio client may terminate its server immediately after the receipt.
        await asyncio.shield(final_score)

    server = build_server(run, on_freeze=score, skill_file=skill_file)

    async def session():
        try:
            serving = asyncio.create_task(server.run_stdio_async())
            try:
                while not serving.done():
                    remaining = run.deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    await asyncio.wait([serving], timeout=remaining)
                await serving
            finally:
                if not serving.done():
                    serving.cancel()
                    await asyncio.gather(serving, return_exceptions=True)
        except TimeoutError:
            status = "timeout"
        else:
            status = "completed"
        if final_score is not None:
            return await final_score
        return await asyncio.to_thread(run.finish,status)

    return asyncio.run(session())


def _parse_snapshots(raw_items: list[str] | None, default_market: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in raw_items or []:
        if "=" in item and item.split("=", 1)[0] in ("cn", "us"):
            m, path_str = item.split("=", 1)
            out[m.strip()] = Path(path_str.strip())
        else:
            out[default_market] = Path(item.strip())
    return out


def add_arguments(p: argparse.ArgumentParser):
    p.add_argument("--cutoff", required=True, help="Decision cutoff date (YYYY-MM-DD or tz-aware ISO timestamp).")
    p.add_argument("--market", default="cn", choices=["cn", "us"], help="Default market timezone (cn=Asia/Shanghai, us=America/New_York).")
    p.add_argument("--markets", default=None, help="Comma-separated allowed markets (e.g. cn,us). Defaults to --market plus mounted snapshots.")
    p.add_argument("--snapshot", action="append", default=None, help="Mounted v2.0 snapshot path (e.g. cn=/path/stock_data/cn or us=/path/stock_data/us/sp500). Repeatable.")
    p.add_argument("--no-verify-snapshot-hashes", action="store_true", help="Skip SHA-256 verification on snapshot startup for faster local dev.")
    p.add_argument("--disable-market", action="store_true", help="Disable market data MCP tools (research-only mode).")
    p.add_argument("--sources", default=",".join(DEFAULT_SOURCES), help="Comma-separated allowed research sources.")
    p.add_argument("--universe", default=None, help="Optional comma-separated allowed stock symbols.")
    p.add_argument("--financials", help="Frozen structured financial statements SQLite file.")
    p.add_argument("--corpus", default=None, help="Optional path to frozen local research corpus SQLite.")
    p.add_argument("--cache", default=None, help="Optional path to persistent gateway cache SQLite.")
    p.add_argument("--cache-mode", default="read_write", choices=["read_write", "offline_only", "refresh"])
    p.add_argument("--audit-log", default=None, help="Optional path to JSONL audit log file.")
    p.add_argument("--max-calls", type=int, default=None, help="Optional maximum tool call budget.")
    p.add_argument("--no-arxiv-online-fallback", action="store_true", help="Disable online arXiv fallback when local corpus is mounted.")
    p.add_argument("--transport", default="stdio", choices=["stdio", "http"], help="MCP transport protocol.")
    return p


def main(argv: list[str] | None = None) -> int:
    return start(add_arguments(argparse.ArgumentParser()).parse_args(argv))


def start(args) -> int:
    sources = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    allowed_markets = [m.strip() for m in args.markets.split(",") if m.strip()] if args.markets else None
    universe = {s.strip() for s in args.universe.split(",") if s.strip()} if args.universe else None
    snapshots = _parse_snapshots(args.snapshot, args.market)
    config = GatewayConfig.from_cutoff_date(
        args.cutoff,
        market=args.market,
        allowed_markets=allowed_markets,
        allowed_sources=sources,
        financials_path=args.financials,
        universe=universe,
        corpus_path=Path(args.corpus) if args.corpus else None,
        cache_path=Path(args.cache) if args.cache else None,
        cache_mode=args.cache_mode,
        audit_log_path=Path(args.audit_log) if args.audit_log else None,
        max_calls=args.max_calls,
        allow_arxiv_online_fallback=not args.no_arxiv_online_fallback,
        enable_market_tools=not args.disable_market,
        snapshots=snapshots or None,
        verify_snapshot_hashes=not args.no_verify_snapshot_hashes,
    )
    with ResearchGateway(config) as gateway:
        server = build_research_mcp_server(gateway)
        if args.transport == "stdio":
            asyncio.run(server.run_stdio_async())
        else:
            asyncio.run(server.run_streamable_http_async())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
