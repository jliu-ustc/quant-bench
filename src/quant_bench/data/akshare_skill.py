"""Invoke the AKShare Skill's official AKTools stdio transport. No disk dataset."""
import asyncio
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from quant_bench.contracts import DataUnavailable


def data_proxy_env():
    """Return runtime proxy overrides for market data and research subprocesses."""
    path = Path(sys.prefix) / "etc/quant-bench/aktools-proxy.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    keys = {"http_proxy", "https_proxy", "no_proxy"}
    if not isinstance(config, dict) or config.keys() != keys or not all(isinstance(v, str) for v in config.values()):
        raise ValueError(f"{path}: expected string values for http_proxy, https_proxy and no_proxy")
    return {name: value for key, value in config.items() for name in (key, key.upper())}


def aktools_env():
    env = {k: v for k, v in os.environ.items() if k.lower() in {
        "path", "home", "lang", "http_proxy", "https_proxy", "no_proxy", "ssl_cert_file"}}
    env.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.update(data_proxy_env())
    return env


class OnlineSkill:
    def __init__(self, progress=None):
        self.progress = progress

    def fetch(self, name, params):
        try:
            return asyncio.run(asyncio.wait_for(self._fetch(name, params), timeout=90))
        except Exception as exc:
            raise DataUnavailable(f"AKTools {name} unavailable ({type(exc).__name__})") from exc

    async def _fetch(self, name, params):
        binary = os.getenv("AKTOOLS_MCP", str(Path(sys.executable).parent / "aktools-mcp"))
        with ExitStack() as stack:
            cwd = stack.enter_context(TemporaryDirectory(dir="/dev/shm"))
            err = stack.enter_context(open(os.devnull, "w"))
            server = StdioServerParameters(command=binary, cwd=cwd, env=aktools_env())
            async with stdio_client(server, errlog=err) as (reader, writer), ClientSession(reader, writer) as client:
                await client.initialize()
                rows = []
                total = None
                while True:
                    result = await client.call_tool("get_data", {
                        "name": name, "params": params, "offset": len(rows), "max_rows": 1000})
                    wire = result.model_dump(by_alias=True)
                    if wire.get("isError"):
                        if self.progress is not None:
                            detail = "\n".join(block.text for block in result.content if block.type == "text")
                            self.progress("aktools_error", interface=name, offset=len(rows), detail=detail)
                        raise DataUnavailable(f"get_data failed for {name}")
                    page = wire.get("structuredContent") or json.loads(result.content[0].text)
                    page = page.get("result", page)
                    if total is None:
                        total = page["total_rows"]
                    if total != page["total_rows"] or page["offset"] != len(rows):
                        raise DataUnavailable("unstable upstream pagination")
                    rows.extend(page["rows"])
                    if len(rows) == total:
                        return rows
                    if not page["rows"] or len(rows) > total or total > 100000:
                        raise DataUnavailable("incomplete or oversized upstream response")
