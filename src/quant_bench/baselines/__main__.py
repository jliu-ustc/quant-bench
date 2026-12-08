"""Trusted mechanical MCP client. Only the server opens the training and scoring datasets."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .portfolio import METHODS as PORTFOLIO_METHODS, strategy_source


async def call(client, name, **arguments):
    reply = await client.call_tool(name, arguments)
    if reply.is_error:
        raise RuntimeError(f"{name}: {reply.content[0].text}")
    return reply.structured_content or json.loads(reply.content[0].text)


async def script(client, source):
    result = await call(client, "run_python", source=source)
    if result["exit_code"]:
        raise RuntimeError(result["output"][-1000:])
    return result["output"]


async def compete(kind, method):
    sys.stdin.read()
    spec = StdioServerParameters(**json.loads(os.environ["QUANT_BENCH_MCP"]))
    async with stdio_client(spec) as streams, ClientSession(*streams) as client:
        await client.initialize()
        if kind == "portfolio":
            source = strategy_source(method)
            await script(client, f"from pathlib import Path\np=Path('/work/model')\np.mkdir(exist_ok=True)\n(p/'strategy.py').write_text({source!r})")
        elif kind == "prediction":
            from .prediction import training_script
            await script(client, training_script(method))
        elif kind == "factor":
            from .factor import search_script
            output = await script(client, search_script(method))
            formulas = json.loads(output.strip().splitlines()[-1])
            if not formulas:
                raise ValueError("no eligible training candidate")
            best = None
            for expression in formulas:
                result = await call(client, "trial", source=expression)
                if result.get("status") == "ok":
                    score = result["metrics"].get(result["primary_metric"])
                    if score is not None and (best is None or score > best[0]):
                        best = score, result["candidate"]
                if result.get("remaining", 0) == 0:
                    break
            if best is None:
                await call(client, "submit_final", source=formulas[0])
            else:
                await call(client, "submit_final", candidate=best[1])
            return
        await call(client, "submit_final", bundle_dir="model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("factor", "portfolio", "prediction"))
    parser.add_argument("method")
    args = parser.parse_args()
    if args.kind == "portfolio" and args.method not in PORTFOLIO_METHODS:
        parser.error("unknown portfolio strategy")
    asyncio.run(compete(args.kind, args.method))


if __name__ == "__main__":
    main()
