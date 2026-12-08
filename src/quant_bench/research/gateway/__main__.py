"""Allow launching the MCP server via python -m quant_bench.research.gateway."""
from .mcp_server import main

raise SystemExit(main())
