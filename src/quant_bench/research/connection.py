"""Connect a harness' stdio subprocesses to the same long-lived benchmark run."""
import asyncio
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from mcp.server.stdio import stdio_server
from .gateway.mcp_server import connection_id


class Input:
    def __init__(self, reader):
        self.reader = reader

    async def __aiter__(self):
        async for line in self.reader:
            yield line.decode("utf-8")


class Output:
    def __init__(self, writer):
        self.writer = writer

    async def write(self, text):
        self.writer.write(text.encode("utf-8"))

    async def flush(self):
        await self.writer.drain()


@contextmanager
def local_session(server, root):
    # Some MCP clients probe on a short-lived process and spawn another for calls.
    # Connections share the evaluator, while implicit transport request IDs are local.
    endpoint = str(root / "mcp.sock")
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    errors = []
    stopped = asyncio.Event()

    async def serve():
        sessions = set()

        async def handle(reader, writer):
            connection_id.set(uuid.uuid4().hex)
            task = asyncio.current_task()
            sessions.add(task)
            try:
                async with stdio_server(Input(reader), Output(writer)) as streams:
                    protocol = server._lowlevel_server
                    await protocol.run(*streams, protocol.create_initialization_options())
            except ConnectionError:
                pass
            finally:
                writer.close()
                sessions.discard(task)

        async with await asyncio.start_unix_server(handle, endpoint, limit=8 * 1024 * 1024):
            ready.set()
            await stopped.wait()
        for task in list(sessions):
            task.cancel()
        if sessions:
            await asyncio.gather(*sessions, return_exceptions=True)

    def run():
        try:
            loop.run_until_complete(serve())
        except Exception as exc:
            errors.append(exc)
        finally:
            ready.set()
            loop.run_until_complete(loop.shutdown_default_executor())
            loop.close()

    thread = threading.Thread(target=run, name="quant-bench-mcp")
    thread.start()
    ready.wait()
    try:
        if errors:
            raise RuntimeError("could not start the local MCP session") from errors[0]
        yield [str(Path(__file__).parents[1] / "agent" / "relay.py"), endpoint]
    finally:
        if not loop.is_closed():
            loop.call_soon_threadsafe(stopped.set)
        thread.join()
