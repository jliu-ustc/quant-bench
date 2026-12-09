"""PIT-audited Research & Market Gateway and standalone MCP Server."""
from .adapters import SubprocessUpstreamAdapter, UpstreamAdapter, github_browse_swh
from .auditor import (
    IngressAuditor,
    ValidatedCalendarQuery,
    ValidatedCodeQuery,
    ValidatedMarketBars,
    ValidatedSearch,
    ValidatedSymbolMeta,
    ValidatedUniverseQuery,
    infer_symbol_market,
)
from .cache import GatewayCache, canonical_doc_key, canonical_market_key, canonical_search_key
from .config import (
    ALL_SUPPORTED_SOURCES,
    AuditRejection,
    BLOCKED_SOURCE_REASONS,
    CODE_SOURCES,
    DEFAULT_MARKET_COLUMNS,
    DEFAULT_SOURCES,
    GatewayConfig,
    MARKET_COLUMNS,
    MARKET_TIMEZONES,
    NEWS_SOURCES,
    PAPER_SOURCES,
    UNIVERSE_MARKET_MAP,
)
from .market import ExternalMarketAdapter, MarketGateway, MarketUpstreamAdapter
from .pipeline import ResearchGateway
from quant_bench.research.gateway.documents import AuditLogger, EgressVerifier


def build_research_mcp_server(*args, **kwargs):
    from .mcp_server import build_research_mcp_server as _build
    return _build(*args, **kwargs)


def build_gateway_instructions(*args, **kwargs):
    from .mcp_server import build_gateway_instructions as _build
    return _build(*args, **kwargs)


__all__ = [
    "ALL_SUPPORTED_SOURCES",
    "AuditLogger",
    "AuditRejection",
    "BLOCKED_SOURCE_REASONS",
    "CODE_SOURCES",
    "DEFAULT_MARKET_COLUMNS",
    "DEFAULT_SOURCES",
    "EgressVerifier",
    "ExternalMarketAdapter",
    "GatewayCache",
    "GatewayConfig",
    "IngressAuditor",
    "MARKET_COLUMNS",
    "MARKET_TIMEZONES",
    "MarketGateway",
    "MarketUpstreamAdapter",
    "NEWS_SOURCES",
    "PAPER_SOURCES",
    "ResearchGateway",
    "SubprocessUpstreamAdapter",
    "UNIVERSE_MARKET_MAP",
    "UpstreamAdapter",
    "ValidatedCalendarQuery",
    "ValidatedCodeQuery",
    "ValidatedMarketBars",
    "ValidatedSearch",
    "ValidatedSymbolMeta",
    "ValidatedUniverseQuery",
    "build_gateway_instructions",
    "build_research_mcp_server",
    "canonical_doc_key",
    "canonical_market_key",
    "canonical_search_key",
    "github_browse_swh",
    "infer_symbol_market",
]
