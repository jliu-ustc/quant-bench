"""One stdio connection owns one benchmark Run."""
import asyncio
import json
import time
from contextvars import ContextVar
from typing import Annotated
from pydantic import Field
from quant_bench.data.policy import BarField
from quant_bench.data.research_material import research_guidance
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent

from quant_bench.contracts import DataUnavailable
from .protocol import instructions


connection_id = ContextVar("mcp_connection_id", default="stdio")


def build_server(run, *, on_freeze=None, skill_file=None):
    public = run.task.public_config()
    guidance = instructions(run.task)
    if run.materials:
        guidance += "\n" + research_guidance(run.task.research_sources)
    if skill_file and run.task.prediction_inputs != "alpha158":
        from pathlib import Path
        guidance += "\n" + Path(skill_file).read_text(encoding="utf-8")
    server = MCPServer("quant-bench", instructions=guidance + "\n" + json.dumps(public, ensure_ascii=False))

    async def dispatch(ctx, name, args, request_id, *, client_tokens=None):
        key = ("client:" + request_id) if request_id is not None else (f"mcp:{connection_id.get()}:{ctx.request_id}")
        def log(kind, text):
            if getattr(run, "harness", None) == "mcp":
                run.report.notify("agent_io", kind=kind, name=name, id=key, text=text)

        log("call", json.dumps(args, ensure_ascii=False))
        try:
            result = await asyncio.to_thread(run.dispatch, name, args, key, client_tokens=client_tokens)
        except (ValueError, KeyError, TypeError, DataUnavailable, TimeoutError) as exc:
            log("error", str(exc))
            # Run already recorded this rejection. Return the same MCP error directly
            # so the SDK does not emit a second diagnostic for this call.
            return CallToolResult(is_error=True, content=[TextContent(
                type="text", text=f"Error executing tool {name}: {exc}")])
        log("result", json.dumps(result, ensure_ascii=False))
        return result

    if run.materials:
        @server.tool()
        async def search_research(query: str, ctx: Context, source: str | None = None,
                                  as_of: str | None = None, offset: int = 0, request_id: str | None = None, start_date: str | None = None) -> dict:
            """Search an optional research source. See the task instructions for enabled sources, query formats, and the date cutoff."""
            return await dispatch(ctx, "search_research", dict(query=query, source=source, as_of=as_of,
                                                               offset=offset, start_date=start_date), request_id)

        @server.tool()
        async def read_research(result_id: str, ctx: Context, offset: int = 0, part: str = "text", request_id: str | None = None,
                                as_of: str | None = None) -> dict:
            """Read a page from the exact version returned by search_research."""
            return await dispatch(ctx, "read_research", dict(result_id=result_id, offset=offset, part=part, as_of=as_of), request_id)

    if run.task.admission:
        @server.tool()
        async def list_reference_factors(ctx: Context, offset: int = 0, limit: int = 20,
                                         request_id: str | None = None) -> dict:
            """List formulas in this run's fixed reference library. Pagination starts at zero."""
            return await dispatch(ctx, "list_reference_factors", dict(offset=offset, limit=limit), request_id)

    if run.task.prediction_inputs != "alpha158":
        @server.tool()
        async def search_interfaces(keyword: str, ctx: Context, request_id: str | None = None) -> dict:
            """List matching market data interfaces for this task."""
            return await dispatch(ctx, "search_interfaces", {"keyword": keyword}, request_id)

        @server.tool()
        async def describe_interface(interface: str, ctx: Context, request_id: str | None = None) -> dict:
            """Describe fields and training dates."""
            return await dispatch(ctx, "describe_interface", {"interface": interface}, request_id)

        @server.tool()
        async def aggregate_result(result_id: str, column: str, operation: str, ctx: Context,
                                   request_id: str | None = None) -> dict:
            """Aggregate an entire market data result."""
            return await dispatch(ctx, "aggregate_result", dict(result_id=result_id, column=column,
                                                               operation=operation), request_id)

        @server.tool()
        async def compute_result(result_id: str, source: str, ctx: Context, request_id: str | None = None) -> dict:
            """Compute on all rows of a market data result."""
            return await dispatch(ctx, "compute_result", dict(result_id=result_id, source=source), request_id)

        @server.tool()
        async def get_data(symbol: str, start: str, end: str, columns: Annotated[list[BarField], Field(min_length=1)],
                           ctx: Context, request_id: str | None = None) -> dict:
            """Query training bars. The date is returned automatically; do not include date in columns."""
            return await dispatch(ctx, "get_data", dict(symbol=symbol, start=start, end=end, columns=columns), request_id)


    if run.research:
        @server.tool()
        async def run_python(source: str, ctx: Context, request_id: str | None = None) -> dict:
            """Run Python in this task's private training container."""
            return await dispatch(ctx, "run_python", {"source": source}, request_id)

        @server.tool()
        async def trial(bundle_dir: str, ctx: Context, request_id: str | None = None) -> dict:
            """Validate a snapshot of a /work-relative inference bundle."""
            return await dispatch(ctx, "trial", {"bundle_dir": bundle_dir}, request_id)

        @server.tool()
        async def submit_final(candidate: int, ctx: Context, request_id: str | None = None) -> dict:
            """Freeze one successful official candidate."""
            return await freeze(ctx, {"candidate": candidate}, request_id)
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
            remaining = run.started + run.task.timeout_seconds - time.monotonic()
            await asyncio.wait_for(server.run_stdio_async(), remaining)
        except TimeoutError:
            status = "timeout"
        else:
            status = "completed"
        if final_score is not None:
            return await final_score
        return await asyncio.to_thread(run.finish,status)

    return asyncio.run(session())
