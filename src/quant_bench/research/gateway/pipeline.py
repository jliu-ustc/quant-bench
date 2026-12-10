"""Core 4-stage PIT Research & Market Gateway orchestrating Ingress -> Cache -> Upstream -> Egress."""
from __future__ import annotations

import hashlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable

from quant_bench.contracts import DataUnavailable
from quant_bench.research.gateway.paper_ranking import dedup, rank
from quant_bench.data.snapshot.financials import FinancialStatements
from quant_bench.data.session import research_visible
from quant_bench.data.snapshot.corpus import LocalResearchStore, STOCK_NEWS_SOURCES, StockNewsQuery
from quant_bench.data.snapshot.store import LocalSnapshotStore
from .adapters import SubprocessUpstreamAdapter, UpstreamAdapter
from .auditor import IngressAuditor
from .cache import GatewayCache
from .config import (
    AuditRejection,
    CODE_SOURCES,
    GatewayConfig,
    NEWS_SOURCES,
    PAPER_SOURCES,
)
from .market import MarketGateway, MarketUpstreamAdapter
from quant_bench.research.gateway.documents import AuditLogger, EgressVerifier


class ResearchGateway:
    """Unified PIT-audited research & market gateway shared by standalone MCP and embedded runs."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        adapter: UpstreamAdapter | None = None,
        market_adapter: MarketUpstreamAdapter | None = None,
        event_callback: Callable[..., Any] | None = None,
        corpus: LocalResearchStore | dict[str, LocalResearchStore] | None = None,
        cache: GatewayCache | None = None,
        market_stores: dict[str, LocalSnapshotStore] | None = None,
    ):
        self.config = config
        self.financials = (FinancialStatements(config.financials_path)
                           if config.financials_path and "financial_statements" in config.allowed_sources else None)
        self.audit = AuditLogger(callback=event_callback, jsonl_path=config.audit_log_path)
        self.auditor = IngressAuditor(config)
        self.verifier = EgressVerifier(self.audit)
        self.adapter: UpstreamAdapter = (
            adapter if adapter is not None else SubprocessUpstreamAdapter(event_cb=self.audit.emit)
        )

        self._owns_corpus = corpus is None and config.corpus_path is not None
        self.corpus = corpus
        if self._owns_corpus:
            self.corpus = LocalResearchStore(config.corpus_path, max_cutoff=config.research_deadline)
        self._owns_cache = cache is None and config.cache_path is not None
        self.cache: GatewayCache | None = (
            cache
            if cache is not None
            else (GatewayCache(config.cache_path) if config.cache_path is not None else None)
        )

        self.market: MarketGateway | None = (
            MarketGateway(
                config,
                auditor=self.auditor,
                audit=self.audit,
                cache=self.cache,
                adapter=market_adapter,
                stores=market_stores,
            )
            if config.enable_market_tools
            else None
        )

        self._started = time.monotonic()
        self._deadline_mono = self._started + config.timeout_seconds
        self._calls_used = 0
        self._handles: dict[str, dict] = {}
        self._pages: dict[tuple, tuple[list[dict], dict[str, str]]] = {}
        self._mem_fulltext: dict[str, tuple[str, str]] = {}

    def tools(self) -> dict[str, Callable]:
        """The only research operations available in this session."""
        sources = set(self.config.allowed_sources)
        tools = {}
        if sources & set(PAPER_SOURCES):
            tools["search_papers"] = self.search_papers
        if sources & set(NEWS_SOURCES):
            tools["search_news"] = self.search_news
        if sources & set(CODE_SOURCES):
            tools["browse_code"] = self.browse_code
        if self.financials:
            tools["get_financial_statements"] = self.get_financial_statements
        if sources - {"financial_statements"}:
            tools["read_document"] = self.read
        if self.market is not None:
            tools.update(get_market_bars=self.get_market_bars, summarize_market_bars=self.summarize_market_bars,
                         get_trading_calendar=self.get_trading_calendar, aggregate_result=self.aggregate_result,
                         compute_result=self.compute_result)
            if self.market.stores or self.config.market_period is None:
                tools.update(get_universe_members=self.get_universe_members, get_symbol_meta=self.get_symbol_meta)
        return tools

    def get_financial_statements(self, symbol, as_of=None, report_period=None, statement_type=None, offset=0, limit=30):
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            request = self.auditor.validate_financials(symbol, as_of, report_period, statement_type, offset, limit)
        except AuditRejection as exc:
            self.audit.emit("audit_reject", tool="get_financial_statements", **exc.to_dict())
            raise
        self._calls_used += 1
        result = self.financials.read(*request)
        self.audit.emit("financial_statements", symbol=result["symbol"], as_of=result["as_of"],
                        report_period=result["report_period"], items=len(result["items"]))
        return result

    def _result_operation(self, operation, *args):
        self.auditor.check_budget(self._calls_used, self._deadline_mono)
        self._calls_used += 1
        return operation(*args)

    def aggregate_result(self, result_id: str, column: str, operation: str) -> dict:
        return self._result_operation(self._require_market().aggregate_result, result_id, column, operation)

    def compute_result(self, result_id: str, source: str) -> dict:
        return self._result_operation(self._require_market().compute_result, result_id, source)

    def close(self) -> None:
        if self.market is not None:
            self.market.close()
        if self._owns_corpus and self.corpus is not None:
            self.corpus.close()
            self._owns_corpus = False
        if self._owns_cache and self.cache is not None:
            self.cache.close()
            self._owns_cache = False

    def __enter__(self) -> "ResearchGateway":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _remaining_timeout(self) -> float:
        return min(self.config.per_request_timeout, max(0.0, self._deadline_mono - time.monotonic()))

    # ---- Research Materials (Papers, News/Announcements, Codebases) ----

    def _corpus_for(self, source: str) -> LocalResearchStore | None:
        return self.corpus.get(source) if isinstance(self.corpus, dict) else self.corpus

    def _fetch_verified_source(self, source: str, query: Any, cutoff: datetime) -> tuple[list[dict], str]:
        cutoff_iso = cutoff.isoformat()
        mode = self.config.cache_mode

        # Tier 0: Frozen local corpus (read-only SQLite FTS5, e.g., 14k arXiv v1 library)
        stock_query = isinstance(query, StockNewsQuery)
        local_only = stock_query and query.symbol is None
        corpus = self._corpus_for(source)
        if corpus is not None and source in corpus.available_sources():
            if stock_query:
                raw_rows, status = corpus.search_stock_news(source, query, cutoff, self.config.universe)
            else:
                raw_rows, status = corpus.search_source(source, query, cutoff)
            verified = self.verifier.verify_batch(raw_rows, expected_source=source, cutoff=cutoff)
            # A source hit stays local. Online runs may fill missing coverage from the same source.
            if local_only or verified or (source == "arxiv" and not self.config.allow_arxiv_online_fallback) or (
                    mode == "offline_only" and source != "arxiv"):
                self.audit.emit(
                    "audit_corpus_hit",
                    source=source,
                    cutoff=cutoff_iso,
                    count=len(verified),
                    status=status,
                )
                return verified, f"corpus:{status}"

        if local_only:
            return [], "no_local_coverage"

        # Only a validated single stock can reach the AKShare adapter or its cache.
        upstream_query = " ".join(filter(None, query)) if stock_query else query

        # Tier 1: Persistent SQLite search cache
        if self.cache is not None and mode != "refresh":
            cached = self.cache.get_search(source, query, cutoff_iso)
            if cached is not None:
                cached_rows, cached_status = cached
                verified = self.verifier.verify_batch(cached_rows, expected_source=source, cutoff=cutoff)
                self.audit.emit(
                    "audit_cache_hit",
                    layer="search",
                    source=source,
                    cutoff=cutoff_iso,
                    count=len(verified),
                    status=cached_status,
                )
                return verified, f"cache:{cached_status}"

        # Offline-only guard: never touch external network
        if mode == "offline_only":
            self.audit.emit("audit_offline_miss", source=source, cutoff=cutoff_iso)
            return [], "offline_miss"

        # Tier 2 / Stage 3: Host-isolated upstream fetch
        timeout = self._remaining_timeout()
        if timeout <= 0:
            return [], "timeout"
        started = time.monotonic()
        raw_rows, status = self.adapter.fetch_search(source, upstream_query, cutoff, timeout)
        elapsed = round(time.monotonic() - started, 3)

        # Stage 4: Zero-trust egress PIT verification
        verified = self.verifier.verify_batch(raw_rows, expected_source=source, cutoff=cutoff)
        self.audit.emit(
            "audit_upstream_fetch",
            source=source,
            cutoff=cutoff_iso,
            raw_count=len(raw_rows),
            verified_count=len(verified),
            status=status,
            seconds=elapsed,
        )

        # Persist verified results to SQLite cache
        if self.cache is not None and status in ("ok", "partial"):
            cacheable_rows = [{**v["metadata"], "abstract": v["text"]} for v in verified]
            self.cache.put_search(source, query, cutoff_iso, cacheable_rows, status)
            for v in verified:
                self.cache.put_document(
                    doc_key=v["doc_key"],
                    source=source,
                    version=v["metadata"].get("version", ""),
                    available_at=v["metadata"]["available_at"],
                    part="text",
                    text=v["text"],
                    sha256=v["sha256"],
                    meta=v["metadata"],
                )

        return verified, status

    def _register_entries(self, verified_items: list[dict], cutoff: datetime) -> list[dict]:
        entries: list[dict] = []
        for item in verified_items:
            handle = uuid.uuid4().hex
            meta = dict(item["metadata"])
            text = item["text"]
            doc_key = item["doc_key"]
            digest = item["sha256"]
            self._handles[handle] = {
                "metadata": meta,
                "text": text,
                "cutoff": cutoff,
                "doc_key": doc_key,
                "sha256": digest,
            }
            self.audit.emit(
                "audit_allow_document",
                result_id=handle,
                source=meta["source"],
                version=meta.get("version"),
                available_at=meta["available_at"],
                cutoff=cutoff.isoformat(),
                doc_key=doc_key,
                sha256=digest,
            )
            entries.append(dict(meta, result_id=handle, preview=text[:320]))
        return entries

    def search(
        self,
        query: str,
        source: str | None = None,
        as_of: str | None = None,
        offset: int = 0,
        start_date: str | None = None,
        *,
        category: str | None = None,
        symbol: str | None = None,
    ) -> dict:
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            req = self.auditor.validate_search(
                query=query,
                source=source,
                as_of=as_of,
                offset=offset,
                start_date=start_date,
                category=category, symbol=symbol,
            )
        except AuditRejection as rej:
            self.audit.emit(
                "audit_reject",
                tool=f"search_{category}" if category else "search",
                **rej.to_dict(),
            )
            raise

        self._calls_used += 1
        page_key = (req.query, req.sources, req.cutoff)
        if req.offset and page_key not in self._pages:
            rej = AuditRejection("REJECT_INVALID_OFFSET", "search from offset 0 first", field_name="offset")
            self.audit.emit("audit_reject", tool="search", **rej.to_dict())
            raise rej

        if not req.offset:
            groups: dict[str, list[dict]] = {}
            statuses: dict[str, str] = {}
            if len(req.sources) == 1:
                s = req.sources[0]
                groups[s], statuses[s] = self._fetch_verified_source(s, req.query, req.cutoff)
            else:
                queries = {s: self.auditor.validate_search(query=query, source=s, as_of=as_of,
                                                           category=category, start_date=start_date, symbol=symbol).query
                           for s in req.sources}
                with ThreadPoolExecutor(max_workers=len(req.sources)) as pool:
                    pending = {s: pool.submit(self._fetch_verified_source, s, q, req.cutoff)
                               for s, q in queries.items()}
                    for s, fut in pending.items():
                        groups[s], statuses[s] = fut.result()

            ordered = self._merge_and_rank(groups, req.sources, req.raw_query)
            entries = self._register_entries(ordered, req.cutoff)
            self._pages[page_key] = (entries, statuses)

        entries, statuses = self._pages[page_key]
        ps = self.config.page_size
        page = entries[req.offset : req.offset + ps]
        next_offset = req.offset + ps if req.offset + ps < len(entries) else None
        self.audit.emit(
            "audit_allow_search",
            sources=statuses,
            cutoff=req.cutoff.isoformat(),
            count=len(entries),
            offset=req.offset,
        )
        return {
            "results": page,
            "sources": statuses,
            "cutoff": req.cutoff.isoformat(),
            "total_results": len(entries),
            "next_offset": next_offset,
        }

    def _merge_and_rank(self, groups: dict[str, list[dict]], sources: tuple[str, ...], raw_query: str) -> list[dict]:
        if all(s in STOCK_NEWS_SOURCES for s in sources) and raw_query:
            # For a multi-source topic search, preserve each source's relevance order.
            from itertools import zip_longest
            return [doc for batch in zip_longest(*(groups[s] for s in sources)) for doc in batch if doc]
        if all(source in NEWS_SOURCES or source in CODE_SOURCES for source in sources):
            items = [item for source in sources for item in groups[source]]
            return sorted(
                items,
                key=lambda v: (datetime.fromisoformat(v["metadata"]["available_at"]), v["metadata"].get("url") or v["metadata"]["title"]),
                reverse=True,
            )

        by_version: dict[str, dict] = {}
        raw_groups: dict[str, list[dict]] = {}
        for s, items in groups.items():
            raw_groups[s] = []
            for v in items:
                flat = {**v["metadata"], "abstract": v["text"]}
                by_version[flat["version"]] = v
                raw_groups[s].append(flat)
        deduped = sorted(dedup(raw_groups), key=lambda p: p["version"])
        ranked, _ = rank(deduped, [raw_query])
        return [by_version[p["version"]] for p in ranked if p["version"] in by_version]

    def search_papers(self, query: str, source: str = "all", as_of: str | None = None, offset: int = 0) -> dict:
        return self.search(query=query, source=source, as_of=as_of, offset=offset, category="papers")

    def search_news(
        self,
        query: str = "",
        source: str = "cninfo_announcements",
        as_of: str | None = None,
        start_date: str | None = None,
        offset: int = 0,
        symbol: str | None = None,
    ) -> dict:
        return self.search(query=query, source=source, as_of=as_of, start_date=start_date, offset=offset, category="news", symbol=symbol)

    def browse_code(self, repo: str, path: str = "", as_of: str | None = None) -> dict:
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            req = self.auditor.validate_code_query(repo=repo, path=path, as_of=as_of)
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="browse_code", **rej.to_dict())
            raise

        self._calls_used += 1
        query_str = f"{req.repo} {req.path}".strip()
        verified, status = self._fetch_verified_source("github", query_str, req.cutoff)
        entries = self._register_entries(verified, req.cutoff)
        self.audit.emit(
            "audit_allow_code",
            repo=req.repo,
            path=req.path,
            cutoff=req.cutoff.isoformat(),
            status=status,
            count=len(entries),
        )
        return {
            "results": entries,
            "sources": {"github": status},
            "cutoff": req.cutoff.isoformat(),
        }

    def read(self, result_id: str, offset: int = 0, part: str = "text", as_of: str | None = None) -> dict:
        handle_rec = self._handles.get(result_id) if isinstance(result_id, str) else None
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            effective_cutoff = self.auditor.validate_read(
                result_id=result_id,
                offset=offset,
                part=part,
                as_of=as_of,
                handle_record=handle_rec,
            )
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="read_document", **rej.to_dict())
            raise

        self._calls_used += 1
        assert handle_rec is not None
        meta = dict(handle_rec["metadata"])
        source = meta["source"]
        doc_key = handle_rec["doc_key"]
        text = handle_rec["text"]

        if part == "fulltext" and source in ("arxiv", "cninfo_announcements"):
            text, extra_digest = self._load_fulltext(doc_key, source, meta, effective_cutoff)
            if extra_digest:
                meta["fulltext_sha256"] = extra_digest

        chunk = self.config.read_chunk_chars
        end = offset + chunk
        next_offset = end if end < len(text) else None
        return dict(
            meta,
            result_id=result_id,
            part=part,
            text=text[offset:end],
            total_chars=len(text),
            next_offset=next_offset,
        )

    def _load_fulltext(self, doc_key: str, source: str, meta: dict, cutoff: datetime) -> tuple[str, str | None]:
        if doc_key in self._mem_fulltext:
            return self._mem_fulltext[doc_key]

        doc_id = meta.get("doc_id")
        corpus = self._corpus_for(source)
        if corpus is not None and isinstance(doc_id, str):
            res = corpus.read_fulltext(doc_id, cutoff)
            if res is not None:
                ft_text, ft_sha = res
                self._mem_fulltext[doc_key] = (ft_text, ft_sha)
                self.audit.emit("audit_corpus_hit", layer="fulltext", source=source, doc_key=doc_key, sha256=ft_sha)
                return ft_text, ft_sha

        if self.cache is not None and self.config.cache_mode != "refresh":
            cached = self.cache.get_document(doc_key, part="fulltext")
            if cached is not None and research_visible(cached["available_at"], cutoff):
                self._mem_fulltext[doc_key] = (cached["text"], cached["sha256"])
                self.audit.emit("audit_cache_hit", layer="fulltext", source=source, doc_key=doc_key, sha256=cached["sha256"])
                return cached["text"], cached["sha256"]

        if self.config.cache_mode == "offline_only":
            raise DataUnavailable(f"fulltext for {doc_key} is unavailable in offline_only mode")

        timeout = self._remaining_timeout()
        if timeout <= 0:
            raise AuditRejection("REJECT_TIMEOUT", "research wall-clock budget exhausted")
        ft_text, ft_digest, status = self.adapter.fetch_fulltext(source, meta, cutoff, timeout)
        if status != "ok" or ft_text is None:
            self.audit.emit("audit_upstream_error", layer="fulltext", source=source, doc_key=doc_key, status=status)
            raise DataUnavailable(f"fulltext unavailable from {source} (status={status})")

        sha = ft_digest or hashlib.sha256(ft_text.encode("utf-8")).hexdigest()
        self._mem_fulltext[doc_key] = (ft_text, sha)
        if self.cache is not None:
            self.cache.put_document(
                doc_key=doc_key,
                source=source,
                version=meta.get("version", ""),
                available_at=meta["available_at"],
                part="fulltext",
                text=ft_text,
                sha256=sha,
                meta=meta,
            )
        self.audit.emit("audit_allow_fulltext", source=source, doc_key=doc_key, sha256=sha, chars=len(ft_text))
        return ft_text, sha

    # ---- Market Data (3-Tier Cache-Through: Snapshot -> SQLite Cache -> Audited External Source) ----

    def _require_market(self) -> MarketGateway:
        if self.market is None:
            rej = AuditRejection("REJECT_MARKET_DISABLED", "market tools are disabled in gateway config")
            self.audit.emit("audit_reject", tool="market", **rej.to_dict())
            raise rej
        return self.market

    def get_market_bars(
        self,
        symbol: str,
        start: str,
        end: str,
        price_mode: str | None = None,
        columns: list[str] | None = None,
        offset: int = 0,
        limit: int | None = None,
        as_of: str | None = None,
        market: str | None = None,
    ) -> dict:
        mg = self._require_market()
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            req = self.auditor.validate_market_bars(
                symbol=symbol,
                start=start,
                end=end,
                price_mode=price_mode if price_mode is not None else (self.config.price_mode or "hfq"),
                columns=columns,
                offset=offset,
                limit=limit,
                as_of=as_of,
                market=market,
            )
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="get_market_bars", **rej.to_dict())
            raise
        self._calls_used += 1
        return mg.get_market_bars(req, timeout=self._remaining_timeout())

    def summarize_market_bars(self, result_id: str) -> dict:
        mg = self._require_market()
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            res = mg.summarize_market_bars(result_id)
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="summarize_market_bars", **rej.to_dict())
            raise
        self._calls_used += 1
        return res

    def get_universe_members(self, universe: str, as_of: str | None = None, market: str | None = None) -> dict:
        mg = self._require_market()
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            req = self.auditor.validate_universe_query(universe=universe, as_of=as_of, market=market)
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="get_universe_members", **rej.to_dict())
            raise
        self._calls_used += 1
        return mg.get_universe_members(req)

    def get_trading_calendar(self, start: str, end: str, as_of: str | None = None, market: str | None = None) -> dict:
        mg = self._require_market()
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            req = self.auditor.validate_calendar_query(start=start, end=end, as_of=as_of, market=market)
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="get_trading_calendar", **rej.to_dict())
            raise
        self._calls_used += 1
        return mg.get_trading_calendar(req, timeout=self._remaining_timeout())

    def get_symbol_meta(self, symbols: str | list[str], as_of: str | None = None, market: str | None = None) -> dict:
        mg = self._require_market()
        try:
            self.auditor.check_budget(self._calls_used, self._deadline_mono)
            req = self.auditor.validate_symbol_meta(symbols=symbols, as_of=as_of, market=market)
        except AuditRejection as rej:
            self.audit.emit("audit_reject", tool="get_symbol_meta", **rej.to_dict())
            raise
        self._calls_used += 1
        return mg.get_symbol_meta(req)
