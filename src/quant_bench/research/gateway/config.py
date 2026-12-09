"""Configuration, source taxonomy, and structured errors for the PIT Research & Market Gateway."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from quant_bench.contracts import CandidateError


MARKET_TIMEZONES: dict[str, str] = {
    "cn": "Asia/Shanghai",
    "us": "America/New_York",
}

MARKET_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "hfq_factor",
    "limit_up",
    "limit_down",
    "no_price_limit",
    "suspended",
)

DEFAULT_MARKET_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "limit_up",
    "limit_down",
    "suspended",
)

UNIVERSE_MARKET_MAP: dict[str, str] = {
    "csi300": "cn",
    "csi500": "cn",
    "csi1000": "cn",
    "csi800": "cn",
    "sp500": "us",
    "nasdaq100": "us",
    "dow30": "us",
}

PAPER_SOURCES: tuple[str, ...] = ("arxiv", "openreview")
NEWS_SOURCES: tuple[str, ...] = (
    "cninfo_announcements",
    "alternative_news_cctv",
    "akshare_news",
    "akshare_reports",
    "sec_edgar",
)
CODE_SOURCES: tuple[str, ...] = ("github",)

ALL_SUPPORTED_SOURCES: tuple[str, ...] = PAPER_SOURCES + NEWS_SOURCES + CODE_SOURCES + ("financial_statements",)

# Default enabled allowlist: clean PIT sources only (no alphaXiv, no Semantic Scholar, no DuckDuckGo).
DEFAULT_SOURCES: tuple[str, ...] = (
    "arxiv",
    "openreview",
    "cninfo_announcements",
    "alternative_news_cctv",
    "github",
)

# Sources permanently or by-default blocked for PIT integrity / upstream reliability.
BLOCKED_SOURCE_REASONS: dict[str, str] = {
    "alphaxiv": "alphaxiv is disabled for strict PIT safety (AI overviews and latest-version drift).",
    "semantic_scholar": "semantic_scholar is disabled due to upstream unavailability.",
    "duckduckgo": "duckduckgo is disabled by default due to anti-bot blocking and search-ranking PIT leakage.",
}

CacheMode = Literal["read_write", "offline_only", "refresh"]
CNUpstreamProvider = Literal["sina", "baostock"]


class AuditRejection(CandidateError):
    """Raised when the Ingress Auditor rejects an illegal or out-of-policy request."""

    def __init__(self, code: str, reason: str, *, field_name: str | None = None, source: str | None = None):
        super().__init__(f"[{code}] {reason}")
        self.code = code
        self.reason = reason
        self.field_name = field_name
        self.source = source

    def to_dict(self) -> dict:
        out = {"code": self.code, "reason": self.reason}
        if self.field_name is not None:
            out["field"] = self.field_name
        if self.source is not None:
            out["source"] = self.source
        return out


@dataclass(frozen=True)
class GatewayConfig:
    """Immutable policy configuration for a PIT Research & Market Gateway instance."""

    research_deadline: datetime
    market: str = "cn"
    allowed_markets: tuple[str, ...] = ()
    allowed_sources: tuple[str, ...] = DEFAULT_SOURCES
    universe: frozenset[str] | None = None
    members_by_day: dict[date, frozenset[str]] | None = None
    # Benchmark bars include the last training day. Document cutoffs remain decision dates.
    market_period: tuple[date, date] | None = None
    price_mode: str | None = None
    market_fields: tuple[str, ...] = MARKET_COLUMNS
    corpus_path: Path | None = None
    financials_path: Path | None = None
    cache_path: Path | None = None
    cache_mode: CacheMode = "read_write"
    audit_log_path: Path | None = None
    max_calls: int | None = None
    timeout_seconds: float = 3600.0
    per_request_timeout: float = 60.0
    page_size: int = 5
    read_chunk_chars: int = 4096
    allow_arxiv_online_fallback: bool = True
    # Market data settings (3-tier: Snapshot -> SQLite Cache -> Audited External Adapter)
    enable_market_tools: bool = True
    snapshot_paths: tuple[tuple[str, Path], ...] = ()
    verify_snapshot_hashes: bool = True
    market_page_limit: int = 60
    market_max_limit: int = 250
    cn_upstream_provider: CNUpstreamProvider = "sina"

    def __post_init__(self) -> None:
        if self.market not in MARKET_TIMEZONES:
            raise ValueError(f"unsupported market {self.market!r}; expected one of {sorted(MARKET_TIMEZONES)}")
        for m in self.allowed_markets:
            if m not in MARKET_TIMEZONES:
                raise ValueError(f"unsupported allowed_market {m!r}; expected one of {sorted(MARKET_TIMEZONES)}")
        for m, _ in self.snapshot_paths:
            if m not in MARKET_TIMEZONES:
                raise ValueError(f"unsupported snapshot market {m!r}")
        if self.research_deadline.tzinfo is None:
            raise ValueError("research_deadline must be timezone-aware")
        if self.cache_mode not in ("read_write", "offline_only", "refresh"):
            raise ValueError(f"invalid cache_mode {self.cache_mode!r}")
        if self.cn_upstream_provider not in ("sina", "baostock"):
            raise ValueError(f"invalid cn_upstream_provider {self.cn_upstream_provider!r}")
        for src in self.allowed_sources:
            if src in ("alphaxiv", "semantic_scholar"):
                raise ValueError(BLOCKED_SOURCE_REASONS[src])
            if src not in ALL_SUPPORTED_SOURCES:
                raise ValueError(f"unsupported source {src!r}; supported={ALL_SUPPORTED_SOURCES}")
        if self.page_size < 1 or self.read_chunk_chars < 256:
            raise ValueError("invalid pagination or chunk size")
        if self.market_page_limit < 1 or self.market_max_limit < self.market_page_limit:
            raise ValueError("invalid market pagination bounds")

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(MARKET_TIMEZONES[self.market])

    def tz_for_market(self, market: str) -> ZoneInfo:
        return ZoneInfo(MARKET_TIMEZONES[market])

    @property
    def effective_allowed_markets(self) -> tuple[str, ...]:
        if self.allowed_markets:
            return self.allowed_markets
        snap_markets = tuple(dict.fromkeys([self.market, *(m for m, _ in self.snapshot_paths)]))
        return snap_markets

    def snapshot_for_market(self, market: str) -> Path | None:
        for m, p in self.snapshot_paths:
            if m == market:
                return p
        return None

    @classmethod
    def from_cutoff_date(
        cls,
        cutoff_date: str | date,
        *,
        market: str = "cn",
        allowed_markets: tuple[str, ...] | list[str] | None = None,
        allowed_sources: tuple[str, ...] = DEFAULT_SOURCES,
        universe: set[str] | frozenset[str] | None = None,
        financials_path: str | Path | None = None,
        corpus_path: str | Path | None = None,
        cache_path: str | Path | None = None,
        cache_mode: CacheMode = "read_write",
        audit_log_path: str | Path | None = None,
        max_calls: int | None = None,
        timeout_seconds: float = 3600.0,
        allow_arxiv_online_fallback: bool = True,
        enable_market_tools: bool = True,
        snapshot_path: str | Path | None = None,
        snapshots: dict[str, str | Path] | None = None,
        verify_snapshot_hashes: bool = True,
        market_page_limit: int = 60,
        market_max_limit: int = 250,
        cn_upstream_provider: CNUpstreamProvider = "sina",
    ) -> "GatewayConfig":
        if market not in MARKET_TIMEZONES:
            raise ValueError(f"unsupported market {market!r}")
        tz = ZoneInfo(MARKET_TIMEZONES[market])
        if isinstance(cutoff_date, str):
            if len(cutoff_date) == 10:
                deadline = datetime.combine(date.fromisoformat(cutoff_date), time.min, tz)
            else:
                deadline = datetime.fromisoformat(cutoff_date)
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=tz)
        else:
            deadline = datetime.combine(cutoff_date, time.min, tz)

        snap_map: dict[str, Path] = {}
        if snapshot_path is not None:
            snap_map[market] = Path(snapshot_path)
        if snapshots:
            for m, p in snapshots.items():
                snap_map[m] = Path(p)

        return cls(
            research_deadline=deadline,
            market=market,
            allowed_markets=tuple(allowed_markets) if allowed_markets else (),
            allowed_sources=tuple(allowed_sources),
            universe=frozenset(universe) if universe is not None else None,
            financials_path=Path(financials_path) if financials_path else None,
            corpus_path=Path(corpus_path) if corpus_path is not None else None,
            cache_path=Path(cache_path) if cache_path is not None else None,
            cache_mode=cache_mode,
            audit_log_path=Path(audit_log_path) if audit_log_path is not None else None,
            max_calls=max_calls,
            timeout_seconds=timeout_seconds,
            allow_arxiv_online_fallback=allow_arxiv_online_fallback,
            enable_market_tools=enable_market_tools,
            snapshot_paths=tuple(sorted(snap_map.items())),
            verify_snapshot_hashes=verify_snapshot_hashes,
            market_page_limit=market_page_limit,
            market_max_limit=market_max_limit,
            cn_upstream_provider=cn_upstream_provider,
        )
