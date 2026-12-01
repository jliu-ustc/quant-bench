"""Pi extension's stdio helper. The official MCP SDK handles discovery and calls."""
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def emit(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


async def main():
    params = StdioServerParameters(command=sys.executable, args=sys.argv[1:])
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        catalog = await session.list_tools()
        emit({"tools": [tool.model_dump(by_alias=True, exclude_none=True) for tool in catalog.tools]})

        async def call(request):
            try:
                result = await session.call_tool(request["name"], {
                    "request_id": request["id"], **request["args"]})
                emit({"id": request["id"], "error": result.is_error,
                      "content": [p.model_dump(by_alias=True, exclude_none=True) for p in result.content]})
            except Exception as exc:
                emit({"id": request["id"], "error": True, "content": [{"type": "text", "text": str(exc)}]})

        async with asyncio.TaskGroup() as group:
            while line := await asyncio.to_thread(sys.stdin.readline):
                group.create_task(call(json.loads(line)))


if __name__ == "__main__":
    asyncio.run(main())
