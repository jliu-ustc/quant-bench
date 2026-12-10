"""Stage 1: Ingress Auditor — validates every Agent research & market request before execution."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta
from typing import Any

from quant_bench.data.snapshot.corpus import STOCK_NEWS_SOURCES, StockNewsQuery
from quant_bench.data.session import research_visible
from .config import (
    AuditRejection,
    BLOCKED_SOURCE_REASONS,
    CODE_SOURCES,
    DEFAULT_MARKET_COLUMNS,
    GatewayConfig,
    MARKET_TIMEZONES,
    NEWS_SOURCES,
    PAPER_SOURCES,
    UNIVERSE_MARKET_MAP,
)


GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", re.ASCII)
SYMBOL_RE = re.compile(r"^[A-Za-z0-9._-]{1,20}$", re.ASCII)
CN_PREFIX_RE = re.compile(r"^(sh|sz|bj)(\d{6})$", re.IGNORECASE | re.ASCII)
CN_SUFFIX_RE = re.compile(r"^(\d{6})\.(sh|sz|bj)$", re.IGNORECASE | re.ASCII)
US_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9]{0,5}(?:[.-][A-Z]{1,2})?$", re.ASCII)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

CATEGORY_SOURCES: dict[str, tuple[str, ...]] = {
    "papers": PAPER_SOURCES,
    "news": NEWS_SOURCES,
    "code": CODE_SOURCES,
}

SYMBOL_SCOPED_SOURCES = frozenset({
    "cninfo_announcements",
    "akshare_news",
    "akshare_reports",
    "sec_edgar",
})


def infer_symbol_market(symbol: Any) -> tuple[str, str]:
    """Canonicalize stock symbol and automatically infer its market ('cn' or 'us')."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise AuditRejection("REJECT_INVALID_SYMBOL", "symbol must be a non-empty string", field_name="symbol")
    raw = symbol.strip()
    m1 = CN_PREFIX_RE.fullmatch(raw)
    if m1:
        return f"{m1.group(1).lower()}{m1.group(2)}", "cn"
    m2 = CN_SUFFIX_RE.fullmatch(raw)
    if m2:
        return f"{m2.group(2).lower()}{m2.group(1)}", "cn"
    upper = raw.upper()
    if US_TICKER_RE.fullmatch(upper):
        return upper.replace("-", "."), "us"
    raise AuditRejection(
        "REJECT_INVALID_SYMBOL",
        f"unrecognized stock symbol {symbol!r}; expected CN (e.g. sh600519) or US (e.g. AAPL, BRK.B)",
        field_name="symbol",
    )


@dataclass(frozen=True)
class ValidatedSearch:
    sources: tuple[str, ...]
    query: Any
    raw_query: str
    cutoff: datetime
    offset: int
    category: str | None


@dataclass(frozen=True)
class ValidatedCodeQuery:
    repo: str
    path: str
    cutoff: datetime


@dataclass(frozen=True)
class ValidatedMarketBars:
    market: str
    symbol: str
    start: date
    end: date
    price_mode: str
    columns: tuple[str, ...]
    offset: int
    limit: int
    cutoff_date: date


@dataclass(frozen=True)
class ValidatedUniverseQuery:
    market: str
    universe: str
    as_of_date: date


@dataclass(frozen=True)
class ValidatedCalendarQuery:
    market: str
    start: date
    end: date
    cutoff_date: date


@dataclass(frozen=True)
class ValidatedSymbolMeta:
    market: str
    symbols: tuple[str, ...]
    as_of_date: date


class IngressAuditor:
    """Strict Stage-1 gatekeeper enforcing PIT cutoff, allowlists, auto-routing consistency, and budgets."""

    def __init__(self, config: GatewayConfig):
        self.config = config

    def check_budget(self, calls_used: int, deadline_mono: float) -> None:
        if self.config.max_calls is not None and calls_used >= self.config.max_calls:
            raise AuditRejection(
                "REJECT_BUDGET_EXHAUSTED",
                f"research call budget exhausted ({calls_used}/{self.config.max_calls})",
            )
        if time.monotonic() >= deadline_mono:
            raise AuditRejection("REJECT_TIMEOUT", "research wall-clock budget exhausted")

    def resolve_cutoff(self, as_of: str | None, *, market: str | None = None, research=False) -> datetime:
        """Resolve decision cutoff to previous calendar day 23:59:59.999999 in market tz."""
        tz = self.config.tz_for_market(market) if market is not None else self.config.tz
        period = self.config.market_period if market is not None else None
        deadline = (datetime.combine(period[1] + timedelta(days=1), dt_time.min, tz)
                    if period else self.config.research_deadline)
        if research:
            deadline = min(deadline, self.config.research_deadline)
        decision = deadline
        if as_of is not None:
            if not isinstance(as_of, str) or not as_of.strip():
                raise AuditRejection("REJECT_INVALID_CUTOFF", "as_of must be an ISO date or timestamp", field_name="as_of")
            text = as_of.strip()
            try:
                if len(text) == 10:
                    decision = datetime.combine(date.fromisoformat(text), dt_time.min, tz)
                else:
                    decision = datetime.fromisoformat(text)
            except ValueError as exc:
                raise AuditRejection("REJECT_INVALID_CUTOFF", f"invalid as_of format: {text!r}", field_name="as_of") from exc
            if decision.tzinfo is None:
                raise AuditRejection(
                    "REJECT_INVALID_CUTOFF",
                    "full as_of timestamps must include an explicit timezone offset",
                    field_name="as_of",
                )
            if decision > deadline:
                raise AuditRejection(
                    "REJECT_FUTURE_CUTOFF",
                    f"as_of ({decision.isoformat()}) exceeds research deadline ({deadline.isoformat()})",
                    field_name="as_of",
                )
        day = decision.astimezone(tz).date()
        if day <= date(1990, 1, 1):
            raise AuditRejection("REJECT_INVALID_CUTOFF", "cutoff date is out of valid historical range", field_name="as_of")
        cutoff = day - timedelta(days=1)
        if period and (day if research else cutoff) < period[0]:
            raise AuditRejection("REJECT_BEFORE_TRAINING", "date precedes the training period")
        return datetime.combine(cutoff, dt_time.max, tz)

    def _validate_market(self, market: str | None) -> str:
        resolved = self.config.market if market is None else market.strip().lower()
        if resolved not in MARKET_TIMEZONES:
            raise AuditRejection(
                "REJECT_INVALID_MARKET",
                f"unsupported market {market!r}; expected one of {sorted(MARKET_TIMEZONES)}",
                field_name="market",
            )
        if resolved not in self.config.effective_allowed_markets:
            raise AuditRejection(
                "REJECT_MARKET_DISABLED",
                f"market {resolved!r} is disabled; allowed_markets={list(self.config.effective_allowed_markets)}",
                field_name="market",
                source=f"market:{resolved}",
            )
        return resolved

    def _parse_iso_date(self, val: Any, field_name: str) -> date:
        if not isinstance(val, str) or len(val.strip()) != 10:
            raise AuditRejection("REJECT_INVALID_DATE", f"{field_name} must be YYYY-MM-DD", field_name=field_name)
        try:
            return date.fromisoformat(val.strip())
        except ValueError as exc:
            raise AuditRejection("REJECT_INVALID_DATE", f"invalid {field_name}: {val!r}", field_name=field_name) from exc

    def _validate_source(self, source: str | None, category: str | None) -> tuple[str, ...]:
        allowed = self.config.allowed_sources
        if source is None or source == "all":
            if category is None:
                selected = tuple(s for s in allowed if s in PAPER_SOURCES)
            else:
                cat_set = set(CATEGORY_SOURCES[category])
                selected = tuple(s for s in allowed if s in cat_set)
            if not selected:
                raise AuditRejection(
                    "REJECT_SOURCE_DISABLED",
                    f"no enabled sources available for category {category or 'papers'!r}",
                    field_name="source",
                )
            return selected

        if not isinstance(source, str) or not source.strip():
            raise AuditRejection("REJECT_INVALID_SOURCE", "source must be a non-empty string", field_name="source")
        src = source.strip()
        if src in BLOCKED_SOURCE_REASONS:
            raise AuditRejection(
                "REJECT_SOURCE_FORBIDDEN",
                BLOCKED_SOURCE_REASONS[src],
                field_name="source",
                source=src,
            )
        if src not in allowed:
            raise AuditRejection(
                "REJECT_SOURCE_DISABLED",
                f"source {src!r} is not in allowed_sources {list(allowed)}",
                field_name="source",
                source=src,
            )
        if category is not None and src not in CATEGORY_SOURCES[category]:
            raise AuditRejection(
                "REJECT_WRONG_CATEGORY",
                f"source {src!r} does not belong to category {category!r}",
                field_name="source",
                source=src,
            )
        return (src,)

    def validate_search(
        self,
        *,
        query: Any,
        symbol: str | None = None,
        source: str | None = None,
        as_of: str | None = None,
        offset: Any = 0,
        start_date: str | None = None,
        category: str | None = None,
    ) -> ValidatedSearch:
        if not isinstance(query, str) or CONTROL_CHARS_RE.search(query):
            raise AuditRejection("REJECT_INVALID_QUERY", "query must be a printable string", field_name="query")
        cleaned = query.strip()
        if len(cleaned) > 240 or (not cleaned and symbol is None):
            raise AuditRejection("REJECT_INVALID_QUERY", "query length must be between 1 and 240 characters", field_name="query")
        if type(offset) is not int or offset < 0:
            raise AuditRejection("REJECT_INVALID_OFFSET", "offset must be a non-negative integer", field_name="offset")

        sources = self._validate_source(source, category)
        cutoff = self.resolve_cutoff(as_of)
        effective_query: Any = cleaned

        words = cleaned.split(maxsplit=1)
        first = words[0] if words else ""
        legacy_stock = bool(CN_PREFIX_RE.fullmatch(first) or
                            (first in (self.config.universe or ()) and US_TICKER_RE.fullmatch(first)))
        if category == "news" and source == "all":
            by_date = bool(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", first))
            if symbol is not None or (not legacy_stock and not by_date):
                sources = tuple(s for s in sources if s in STOCK_NEWS_SOURCES)
            else:
                sources = tuple(s for s in sources if (s == "alternative_news_cctv") == by_date)
            if not sources:
                raise AuditRejection("REJECT_INVALID_QUERY", "no enabled news source accepts this query")
        if symbol is not None and any(s not in STOCK_NEWS_SOURCES for s in sources):
            raise AuditRejection("REJECT_INVALID_SYMBOL", "symbol is supported for akshare_news and akshare_reports",
                                 field_name="symbol")
        single = sources[0] if len(sources) == 1 else None
        if all(s in STOCK_NEWS_SOURCES for s in sources):
            if symbol is None and legacy_stock:
                symbol = first
                cleaned = words[1] if len(words) == 2 else ""
            if symbol is not None:
                symbol, _ = infer_symbol_market(symbol)
                if self.config.universe is not None and symbol not in self.config.universe:
                    raise AuditRejection("REJECT_SYMBOL_OUT_OF_UNIVERSE", f"stock {symbol!r} is outside the universe",
                                         field_name="symbol")
            effective_query = StockNewsQuery(symbol, cleaned)
        elif any(s in SYMBOL_SCOPED_SOURCES for s in sources):
            symbol = cleaned.split()[0]
            if not SYMBOL_RE.fullmatch(symbol):
                raise AuditRejection("REJECT_INVALID_SYMBOL", f"invalid stock symbol {symbol!r}", field_name="query", source=single)
            if self.config.universe is not None and symbol not in self.config.universe:
                raise AuditRejection(
                    "REJECT_SYMBOL_OUT_OF_UNIVERSE",
                    f"symbol {symbol!r} is not in this task's universe",
                    field_name="query",
                    source=single,
                )

        if single in ("cninfo_announcements", "sec_edgar"):
            try:
                start = date.fromisoformat(start_date) if start_date is not None else cutoff.date() - timedelta(days=364)
            except (TypeError, ValueError) as exc:
                raise AuditRejection("REJECT_INVALID_START_DATE", "start_date must be YYYY-MM-DD", field_name="start_date", source=single) from exc
            if start > cutoff.date():
                raise AuditRejection(
                    "REJECT_FUTURE_START_DATE",
                    f"start_date ({start.isoformat()}) exceeds cutoff date ({cutoff.date().isoformat()})",
                    field_name="start_date",
                    source=single,
                )
            effective_query = (cleaned, start.isoformat())
        elif start_date is not None:
            raise AuditRejection(
                "REJECT_INVALID_START_DATE",
                "start_date is only supported for cninfo_announcements or sec_edgar",
                field_name="start_date",
                source=single,
            )

        if single == "alternative_news_cctv":
            parts = cleaned.split(maxsplit=1)
            day = parts[0]
            try:
                broadcast = date.fromisoformat(day)
            except ValueError as exc:
                raise AuditRejection(
                    "REJECT_INVALID_DATE",
                    "alternative_news_cctv requires YYYY-MM-DD followed by optional keywords",
                    field_name="query",
                    source=single,
                ) from exc
            if day != broadcast.isoformat() or broadcast > cutoff.date():
                raise AuditRejection(
                    "REJECT_FUTURE_DATE",
                    f"broadcast date ({day}) exceeds cutoff date ({cutoff.date().isoformat()})",
                    field_name="query",
                    source=single,
                )
            effective_query = (day, parts[1] if len(parts) > 1 else "")

        if single == "github":
            parts = cleaned.split(maxsplit=1)
            repo = parts[0]
            path = parts[1] if len(parts) > 1 else ""
            code_q = self.validate_code_query(repo=repo, path=path, as_of=as_of)
            effective_query = f"{code_q.repo} {code_q.path}".strip()

        return ValidatedSearch(
            sources=sources,
            query=effective_query,
            raw_query=cleaned,
            cutoff=cutoff,
            offset=offset,
            category=category,
        )

    def validate_code_query(self, *, repo: Any, path: Any = "", as_of: str | None = None) -> ValidatedCodeQuery:
        self._validate_source("github", "code")
        if not isinstance(repo, str) or not GITHUB_REPO_RE.fullmatch(repo.strip()):
            raise AuditRejection(
                "REJECT_INVALID_REPO",
                "repo must match 'owner/repo' (ASCII alphanumerics, '.', '_', '-')",
                field_name="repo",
                source="github",
            )
        clean_repo = repo.strip()
        if any(seg in ("", ".", "..") for seg in clean_repo.split("/")):
            raise AuditRejection("REJECT_INVALID_REPO", "invalid owner/repo segment", field_name="repo", source="github")

        if not isinstance(path, str) or CONTROL_CHARS_RE.search(path):
            raise AuditRejection("REJECT_INVALID_PATH", "path must be a printable string", field_name="path", source="github")
        clean_path = path.strip()
        if clean_path.startswith("/") or "\\" in clean_path or len(clean_path) > 300:
            raise AuditRejection(
                "REJECT_PATH_TRAVERSAL",
                "path must be a relative POSIX path without backslashes",
                field_name="path",
                source="github",
            )
        if clean_path:
            norm = clean_path.rstrip("/")
            if norm and any(seg in ("", ".", "..") for seg in norm.split("/")):
                raise AuditRejection(
                    "REJECT_PATH_TRAVERSAL",
                    "path cannot contain '.', '..', or empty segments",
                    field_name="path",
                    source="github",
                )
            clean_path = norm

        cutoff = self.resolve_cutoff(as_of)
        return ValidatedCodeQuery(repo=clean_repo, path=clean_path, cutoff=cutoff)

    def validate_read(
        self,
        *,
        result_id: Any,
        offset: Any,
        part: Any,
        as_of: str | None,
        handle_record: dict | None,
    ) -> datetime:
        if not isinstance(result_id, str) or handle_record is None:
            raise AuditRejection("REJECT_UNKNOWN_RESULT", "unknown research result_id", field_name="result_id")
        if type(offset) is not int or offset < 0:
            raise AuditRejection("REJECT_INVALID_OFFSET", "offset must be a non-negative integer", field_name="offset")
        if part not in ("text", "fulltext"):
            raise AuditRejection("REJECT_INVALID_PART", "part must be 'text' or 'fulltext'", field_name="part")
        doc_cutoff = handle_record["cutoff"]
        effective_cutoff = min(doc_cutoff, self.resolve_cutoff(as_of))
        if not research_visible(handle_record["metadata"].get("available_at"), effective_cutoff):
            raise AuditRejection(
                "REJECT_FUTURE_CUTOFF",
                "document is not visible at the requested as_of cutoff",
                field_name="as_of",
                source=handle_record["metadata"].get("source"),
            )
        return effective_cutoff

    def validate_market_bars(
        self,
        *,
        symbol: Any,
        start: Any,
        end: Any,
        price_mode: Any = "hfq",
        columns: Any = None,
        offset: Any = 0,
        limit: Any = None,
        as_of: str | None = None,
        market: str | None = None,
    ) -> ValidatedMarketBars:
        if not self.config.enable_market_tools:
            raise AuditRejection("REJECT_MARKET_DISABLED", "market tools are disabled in gateway config")

        canon_sym, inferred_market = infer_symbol_market(symbol)
        if market is not None:
            explicit = self._validate_market(market)
            if explicit != inferred_market:
                raise AuditRejection(
                    "REJECT_MARKET_SYMBOL_MISMATCH",
                    f"symbol {symbol!r} belongs to market {inferred_market!r}, not {explicit!r}",
                    field_name="market",
                    source=f"market:{explicit}",
                )
            resolved_market = explicit
        else:
            resolved_market = self._validate_market(inferred_market)

        if self.config.universe is not None and canon_sym not in self.config.universe:
            raise AuditRejection(
                "REJECT_SYMBOL_OUT_OF_UNIVERSE",
                f"symbol {canon_sym!r} is not in this task's universe",
                field_name="symbol",
                source=f"market:{resolved_market}",
            )

        if self.config.price_mode and price_mode != self.config.price_mode:
            raise AuditRejection("REJECT_INVALID_PRICE_MODE", "use the task price mode", field_name="price_mode")
        if not isinstance(price_mode, str):
            raise AuditRejection("REJECT_INVALID_PRICE_MODE", "price_mode must be 'hfq' or 'raw'", field_name="price_mode")
        pm = price_mode.strip().lower()
        if pm == "qfq":
            raise AuditRejection(
                "REJECT_FORBIDDEN_PRICE_MODE",
                "forward-adjusted ('qfq') prices are forbidden for strict PIT safety; use 'hfq' or 'raw'",
                field_name="price_mode",
                source=f"market:{resolved_market}",
            )
        if pm not in ("hfq", "raw"):
            raise AuditRejection(
                "REJECT_INVALID_PRICE_MODE",
                f"unsupported price_mode {price_mode!r}; expected 'hfq' or 'raw'",
                field_name="price_mode",
                source=f"market:{resolved_market}",
            )

        cutoff_dt = self.resolve_cutoff(as_of, market=resolved_market)
        cutoff_date = cutoff_dt.date()
        start_d = self._parse_iso_date(start, "start")
        end_d = self._parse_iso_date(end, "end")
        if self.config.market_period and start_d < self.config.market_period[0]:
            raise AuditRejection("REJECT_BEFORE_TRAINING", "start precedes the training period", field_name="start")
        if start_d > end_d:
            raise AuditRejection("REJECT_INVALID_DATE_RANGE", "start must be <= end", field_name="start")
        if end_d > cutoff_date:
            raise AuditRejection(
                "REJECT_FUTURE_CUTOFF",
                f"end date ({end_d.isoformat()}) exceeds PIT cutoff date ({cutoff_date.isoformat()})",
                field_name="end",
                source=f"market:{resolved_market}",
            )

        if columns is None:
            cols = tuple(c for c in DEFAULT_MARKET_COLUMNS if c in self.config.market_fields)
        else:
            if not isinstance(columns, (list, tuple)) or not columns:
                raise AuditRejection("REJECT_INVALID_COLUMNS", "columns must be a non-empty list of column names", field_name="columns")
            invalid = [c for c in columns if not isinstance(c, str) or c not in self.config.market_fields]
            if invalid:
                raise AuditRejection(
                    "REJECT_INVALID_COLUMNS",
                    f"unsupported columns {invalid}; allowed={list(self.config.market_fields)}",
                    field_name="columns",
                )
            cols = tuple(dict.fromkeys(columns))

        if type(offset) is not int or offset < 0:
            raise AuditRejection("REJECT_INVALID_OFFSET", "offset must be a non-negative integer", field_name="offset")
        eff_limit = self.config.market_page_limit if limit is None else limit
        if type(eff_limit) is not int or not (1 <= eff_limit <= self.config.market_max_limit):
            raise AuditRejection(
                "REJECT_INVALID_LIMIT",
                f"limit must be an integer in [1, {self.config.market_max_limit}]",
                field_name="limit",
            )

        return ValidatedMarketBars(
            market=resolved_market,
            symbol=canon_sym,
            start=start_d,
            end=end_d,
            price_mode=pm,
            columns=cols,
            offset=offset,
            limit=eff_limit,
            cutoff_date=cutoff_date,
        )

    def validate_universe_query(
        self,
        *,
        universe: Any,
        as_of: str | None = None,
        market: str | None = None,
    ) -> ValidatedUniverseQuery:
        if not self.config.enable_market_tools:
            raise AuditRejection("REJECT_MARKET_DISABLED", "market tools are disabled in gateway config")
        if not isinstance(universe, str) or not universe.strip() or len(universe.strip()) > 64:
            raise AuditRejection("REJECT_INVALID_UNIVERSE", "universe must be a non-empty identifier", field_name="universe")
        u = universe.strip().lower()
        mapped = UNIVERSE_MARKET_MAP.get(u)
        if market is not None:
            resolved_market = self._validate_market(market)
            if mapped is not None and mapped != resolved_market:
                raise AuditRejection(
                    "REJECT_MARKET_SYMBOL_MISMATCH",
                    f"universe {u!r} belongs to market {mapped!r}, not {resolved_market!r}",
                    field_name="market",
                )
        else:
            resolved_market = self._validate_market(mapped if mapped is not None else self.config.market)
        cutoff_date = self.resolve_cutoff(as_of, market=resolved_market).date()
        return ValidatedUniverseQuery(market=resolved_market, universe=u, as_of_date=cutoff_date)

    def validate_calendar_query(
        self,
        *,
        start: Any,
        end: Any,
        as_of: str | None = None,
        market: str | None = None,
    ) -> ValidatedCalendarQuery:
        if not self.config.enable_market_tools:
            raise AuditRejection("REJECT_MARKET_DISABLED", "market tools are disabled in gateway config")
        resolved_market = self._validate_market(market)
        cutoff_date = self.resolve_cutoff(as_of, market=resolved_market).date()
        start_d = self._parse_iso_date(start, "start")
        end_d = self._parse_iso_date(end, "end")
        if self.config.market_period and start_d < self.config.market_period[0]:
            raise AuditRejection("REJECT_BEFORE_TRAINING", "start precedes the training period", field_name="start")
        if start_d > end_d:
            raise AuditRejection("REJECT_INVALID_DATE_RANGE", "start must be <= end", field_name="start")
        if end_d > cutoff_date:
            raise AuditRejection(
                "REJECT_FUTURE_CUTOFF",
                f"end date ({end_d.isoformat()}) exceeds PIT cutoff date ({cutoff_date.isoformat()})",
                field_name="end",
                source=f"market:{resolved_market}",
            )
        return ValidatedCalendarQuery(market=resolved_market, start=start_d, end=end_d, cutoff_date=cutoff_date)

    def validate_financials(self, symbol, as_of, report_period, statement_type, offset, limit):
        self._validate_source("financial_statements", None)
        symbol, market = infer_symbol_market(symbol)
        self._validate_market(market)
        cutoff = self.resolve_cutoff(as_of, market=market, research=True).date()
        decision = cutoff + timedelta(days=1)
        allowed = self.config.universe
        member = allowed is None or symbol in allowed
        if self.config.members_by_day is not None:
            last = max((d for d in self.config.members_by_day if d <= decision), default=None)
            member = member and symbol in self.config.members_by_day.get(last, frozenset())
        if not member:
            raise AuditRejection("REJECT_UNIVERSE", "stock is outside the task universe on the decision date")
        period = self._parse_iso_date(report_period, "report_period").isoformat() if report_period is not None else None
        if statement_type not in (None, "income", "balancesheet", "cashflow", "comprehensive_income", "document"):
            raise AuditRejection("REJECT_STATEMENT_TYPE", "unknown statement_type")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise AuditRejection("REJECT_PAGINATION", "offset must be nonnegative and limit must be 1..100")
        return market, symbol, decision.isoformat(), cutoff.isoformat(), period, statement_type, offset, limit

    def validate_symbol_meta(
        self,
        *,
        symbols: Any,
        as_of: str | None = None,
        market: str | None = None,
    ) -> ValidatedSymbolMeta:
        if not self.config.enable_market_tools:
            raise AuditRejection("REJECT_MARKET_DISABLED", "market tools are disabled in gateway config")
        if isinstance(symbols, str):
            raw_list = [symbols]
        elif isinstance(symbols, (list, tuple)) and 1 <= len(symbols) <= 50:
            raw_list = list(symbols)
        else:
            raise AuditRejection("REJECT_INVALID_SYMBOL", "symbols must be a symbol or list of 1..50 symbols", field_name="symbols")

        canon_syms: list[str] = []
        inferred_markets: set[str] = set()
        for sym in raw_list:
            cs, m = infer_symbol_market(sym)
            canon_syms.append(cs)
            inferred_markets.add(m)

        if len(inferred_markets) > 1:
            raise AuditRejection(
                "REJECT_MARKET_SYMBOL_MISMATCH",
                f"symbols mix multiple markets {sorted(inferred_markets)}; query one market per call",
                field_name="symbols",
            )
        inferred = next(iter(inferred_markets))
        if market is not None:
            explicit = self._validate_market(market)
            if explicit != inferred:
                raise AuditRejection(
                    "REJECT_MARKET_SYMBOL_MISMATCH",
                    f"symbols belong to market {inferred!r}, not {explicit!r}",
                    field_name="market",
                )
            resolved_market = explicit
        else:
            resolved_market = self._validate_market(inferred)

        if self.config.universe is not None:
            bad = [s for s in canon_syms if s not in self.config.universe]
            if bad:
                raise AuditRejection(
                    "REJECT_SYMBOL_OUT_OF_UNIVERSE",
                    f"symbols {bad} are not in this task's universe",
                    field_name="symbols",
                    source=f"market:{resolved_market}",
                )

        cutoff_date = self.resolve_cutoff(as_of, market=resolved_market).date()
        return ValidatedSymbolMeta(
            market=resolved_market,
            symbols=tuple(dict.fromkeys(canon_syms)),
            as_of_date=cutoff_date,
        )
