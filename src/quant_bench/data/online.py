"""Invoke the AKShare Skill's official AKTools stdio transport. No disk dataset."""
import asyncio
import json
import os
import sys
from datetime import date
from threading import Lock
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from anyio.from_thread import start_blocking_portal
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from quant_bench.contracts import DataUnavailable
from quant_bench.data.session import BAOSTOCK_HFQ, BARS, HFQ_SOURCE_OVERRIDES


_baostock_lock = Lock()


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
        symbol, adjust = params.get("symbol"), params.get("adjust")
        if name != BARS or HFQ_SOURCE_OVERRIDES.get(symbol) != BAOSTOCK_HFQ or adjust not in ("hfq", "hfq-factor"):
            return self._fetch_aktools(name, params)
        from .online_sources.baostock import BaoStockClient

        # The SDK shares one socket per process, including across client instances.
        try:
            with _baostock_lock, BaoStockClient() as client:
                if adjust == "hfq-factor":
                    return client.fetch_hfq_factors(symbol, date.today())
                return client.fetch_hfq_bars(symbol, date.fromisoformat(params["start_date"]),
                                             date.fromisoformat(params["end_date"]))
        except Exception as exc:
            raise DataUnavailable(f"BaoStock {symbol} {adjust} unavailable ({type(exc).__name__})") from exc

    def _fetch_aktools(self, name, params):
        try:
            return asyncio.run(asyncio.wait_for(self._fetch(name, params), timeout=90))
        except Exception as exc:
            raise DataUnavailable(f"AKTools {name} unavailable ({type(exc).__name__})") from exc

    async def _fetch(self, name, params):
        async with market_client() as client:
            return await self._read_pages(client, name, params)

    async def _read_pages(self, client, name, params):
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


@asynccontextmanager
async def market_client():
    binary = os.getenv("AKTOOLS_MCP", str(Path(sys.executable).parent / "aktools-mcp"))
    with TemporaryDirectory(dir="/dev/shm") as cwd, open(os.devnull, "w") as err:
        server = StdioServerParameters(command=binary, cwd=cwd, env=aktools_env())
        async with stdio_client(server, errlog=err) as (reader, writer), ClientSession(reader, writer) as client:
            async with asyncio.timeout(90):
                await client.initialize()
            yield client


DEFAULT_MARKET_CONCURRENCY = 8
MAX_READ_ATTEMPTS = 3


def transport_failure(exc):
    if isinstance(exc, BaseExceptionGroup):
        return all(transport_failure(cause) for cause in exc.exceptions)
    return (isinstance(exc, (ConnectionError, EOFError, TimeoutError, BrokenResourceError, ClosedResourceError, EndOfStream))
            or isinstance(exc, MCPError) and exc.code in (CONNECTION_CLOSED, REQUEST_TIMEOUT))


class _MarketConnection:
    """The owning task enters and exits the SDK's stdio and session cancel scopes."""

    def __init__(self):
        self.ready = asyncio.get_running_loop().create_future()
        self.stop = asyncio.Event()
        self.task = asyncio.create_task(self._serve())

    async def _serve(self):
        try:
            async with market_client() as client:
                self.ready.set_result(client)
                await self.stop.wait()
        except Exception as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            elif not transport_failure(exc):
                raise

    async def close(self):
        self.stop.set()
        if not self.ready.done():
            self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            if not self.task.cancelled():
                raise
        finally:
            if not self.ready.done():
                self.ready.set_exception(ConnectionError("market connection closed during startup"))
            # Also consume a startup failure on a worker that never received a request.
            self.ready.exception()


class MarketDataPool(OnlineSkill):
    """Two private AKTools processes for one evaluator, shared by its synchronous callers."""

    def __init__(self, *, concurrency=DEFAULT_MARKET_CONCURRENCY, progress=None):
        super().__init__(progress)
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("market_data_concurrency must be a positive integer")
        self.concurrency = concurrency
        self._slots = asyncio.Semaphore(concurrency)
        self._workers = []
        self._load = [0, 0]
        self._closed = False

    def __enter__(self):
        self._portal_context = start_blocking_portal(name="quant-bench-market")
        self._portal = self._portal_context.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            self._portal.call(self._close)
        finally:
            self._portal_context.__exit__(None, None, None)

    async def _close(self):
        self._closed = True
        # Wait for both child processes even if one reports a teardown error.
        results = await asyncio.gather(*(w.close() for w in self._workers if w), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    def _fetch_aktools(self, name, params):
        try:
            return self._portal.call(self._fetch, name, params)
        except Exception as exc:
            raise DataUnavailable(f"AKTools {name} unavailable ({type(exc).__name__})") from exc

    async def _fetch(self, name, params):
        async with self._slots:
            if self._closed:
                raise ConnectionError("market pool closed")
            if not self._workers:
                self._workers = [_MarketConnection(), _MarketConnection()]
            index = min(range(2), key=self._load.__getitem__)
            self._load[index] += 1
            try:
                return await self._read_with_retry(index, name, params)
            finally:
                self._load[index] -= 1

    async def _read_with_retry(self, index, name, params):
        for attempt in range(1, MAX_READ_ATTEMPTS + 1):
            if self._closed:
                raise ConnectionError("market pool closed")
            worker = self._workers[index]
            if worker is None:
                worker = self._workers[index] = _MarketConnection()
            try:
                async with asyncio.timeout(90):
                    client = await asyncio.shield(worker.ready)
                    return await self._read_pages(client, name, params)
            except Exception as exc:
                if not transport_failure(exc):
                    raise
                # Retire this generation before another process can claim its slot.
                await worker.close()
                if self._workers[index] is worker:
                    self._workers[index] = None
                if attempt == MAX_READ_ATTEMPTS or self._closed:
                    raise
                if self.progress is not None:
                    self.progress("transport_error", reason=f"行情接口 {name} 请求失败（{type(exc).__name__}），"
                                  f"准备第 {attempt + 1}/{MAX_READ_ATTEMPTS} 次读取")
                await asyncio.sleep(0.25 * attempt)


# --- Isolated research source workers & public guidance (from research_material.py) ---
import subprocess

RETRY_STATUSES = {"akshare_reports": {"timeout"}, "duckduckgo": {"blocked", "timeout"}}
RETRY_DELAYS = (1, 2, 4)


def child_env(source=None):
    env = os.environ.copy()
    if source != "openreview":
        for name in ("OPENREVIEW_USER", "OPENREVIEW_USERNAME", "OPENREVIEW_PASS", "OPENREVIEW_PASSWORD"):
            env.pop(name, None)
    return env


def retrieve(source, query, cutoff, seconds):
    # Upstream SDKs perform their own retries. Bound the complete source call,
    # including version verification, using the run's remaining wall time.
    try:
        result = subprocess.run([sys.executable, "-m", "quant_bench.data.online_sources.research_sources"],
                                input=json.dumps([source, query, cutoff.isoformat()]),
                                env={**child_env(source), **data_proxy_env()},
                                capture_output=True, text=True, check=True, timeout=seconds)
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return [], "timeout"
    except (subprocess.CalledProcessError, ValueError):
        return [], "unavailable"


SOURCE_GUIDANCE = {
    "financial_statements": "If a financial statement database is configured, use get_financial_statements(symbol, as_of, report_period, statement_type) for archived statements. Omit report_period for the latest visible period. Items retain filing-specific units and scope. Follow next_offset for more items.",
    "arxiv": "Research papers on arXiv. Search first versions by keyword or ID. Frozen collections also search indexed full text and support legacy IDs. Use read_document with part='fulltext' to read available text.",
    "openreview": "Public paper submissions on OpenReview. Search by keywords.",
    "github": "Historical repository files on GitHub. Pass 'owner/repo' and the file path separately.",
    "cninfo_announcements": "Company announcements filed with CNINFO. Use a task stock symbol followed by optional keywords. You may set start_date (YYYY-MM-DD).",
    "akshare_news": "Equity news. Example: search_news(source='akshare_news', query='分红') searches authorized local stocks. Add symbol='sh600000' for one stock.",
    "akshare_reports": "Equity reports. Example: search_news(source='akshare_reports', symbol='sh600000', query='分红'). Omit query for recent reports, or omit symbol for local keyword search.",
    "alternative_news_cctv": "CCTV evening news transcripts. Use the broadcast date (YYYY-MM-DD) followed by optional keywords.",
}


def research_guidance(sources, timezone="Asia/Shanghai"):
    lines = [
        ("Optional research sources. Use read_document(result_id=...) to read a returned version."
         if set(sources) - {"financial_statements"} else "Optional structured financial statements."),
        f"as_of is the decision date in {timezone}. Only material available by the end of the previous calendar day is visible. Omitting as_of uses the task's research cutoff.",
    ]
    if set(sources) & {"arxiv", "openreview"}:
        lines.append("Use search_papers(query, source='all') for papers.")
    if set(sources) - {"arxiv", "openreview", "github", "financial_statements"}:
        lines.append("Use search_news(query, source=...) for announcements, reports and news.")
    if "github" in sources:
        lines.append("Use browse_code(repo, path) for historical repository files.")
    if set(sources) & {"akshare_news", "akshare_reports"}:
        lines.append("For equity news and reports, online lookup requires symbol. Without symbol, "
                     "no_local_coverage means no local corpus for the source; corpus:ok with zero results means no match.")
    lines.extend(f"- {source}: {SOURCE_GUIDANCE[source]}" for source in sources)
    return "\n".join(lines)
