"""Minimal third-party Harbor agent for the daily factor smoke test. No model access."""
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    if "--check-profile" in sys.argv:
        assert os.environ["QUANT_BENCH_MODEL"] == "offline-model"
        assert os.environ["QUANT_BENCH_BASE_URL"] == "http://127.0.0.1:1/v1"
        assert os.environ["QUANT_BENCH_MAX_TOKENS"] == "16384"
        assert os.environ["QUANT_BENCH_API_KEY"] == "offline-secret-761"
        assert os.environ["CUSTOM_FLAG"] == "sent by config"
        assert not {"UNRELATED_SECRET", "PRIVATE_FIXTURE_KEY", "QUANT_BENCH_CONFIG",
                    "QUANT_BENCH_SNAPSHOT_DIR", "QB_SNAPSHOT_CN"}.intersection(os.environ)
    prompt = sys.stdin.read().strip()
    params = StdioServerParameters(**json.loads(os.environ["QUANT_BENCH_MCP"]))
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        hello = await client.initialize()
        assert hello.instructions.strip() == prompt
        tools = {t.name for t in (await client.list_tools()).tools}
        assert {"get_market_bars", "trial", "submit_final", "run_python"} <= tools
        if "--no-submission" in sys.argv:
            return
        reply = await client.call_tool("submit_final", {"source":"1 - $close/Ref($close, 5)"})
        assert not reply.is_error
        if "--linger-after-freeze" in sys.argv:
            await asyncio.sleep(60)
        if "--exit-after-freeze" in sys.argv:
            return 7


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
