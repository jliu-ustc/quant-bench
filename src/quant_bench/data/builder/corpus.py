"""Offline 8-source point-in-time research corpus builder using existing verification gates."""
from __future__ import annotations

import os
from contextlib import closing
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path

import yaml

from quant_bench.data import research_sources, web_research
from quant_bench.data.akshare_skill import data_proxy_env
from quant_bench.data.policy import SHANGHAI, research_visible
from quant_bench.data.snapshot.corpus import RESEARCH_SOURCES, CorpusWriter, LocalResearchStore
from quant_bench.data.snapshot.schema import FileEntry, atomic_write_json, sha256_file

DEFAULT_CORPUS_SEEDS = {
    "arxiv": [
        "alpha factor mining stock",
        "cross-sectional stock return prediction",
        "portfolio optimization transaction costs",
        "machine learning empirical asset pricing",
        "quantitative trading reinforcement learning",
        "limit order book microstructure china",
    ],
    "openreview": [
        "quantitative finance factor",
        "stock return prediction",
        "portfolio optimization",
    ],
    "semantic_scholar": [
        "formulaic alpha factor",
        "cross-sectional stock return prediction",
        "mean variance portfolio optimization shrinkage",
    ],
    "github": [
        "microsoft/qlib qlib/contrib/data/handler.py",
        "microsoft/qlib qlib/contrib/strategy/signal_strategy.py",
    ],
    "duckduckgo": [],
}


def split_research(base: Path, output: Path) -> dict[str, str]:
    """Export a legacy release without changing its contents or replacing existing files."""
    with closing(LocalResearchStore(base)) as db:
        present = set(db.available_sources())
    unknown = present.difference(*RESEARCH_SOURCES.values())
    if unknown:
        raise ValueError(f"unmapped research sources: {sorted(unknown)}")
    paths = {kind: output / kind / "v1.0.sqlite" for kind, sources in RESEARCH_SOURCES.items()
             if present.intersection(sources)}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    for kind, path in paths.items():
        with CorpusWriter(path) as writer:
            writer.copy_sources(base, RESEARCH_SOURCES[kind])
            writer.finalize()
    return {kind: str(path.resolve()) for kind, path in paths.items()}


def build_research_corpus(
    *,
    db_path: Path,
    symbols: list[str],
    start_date: date,
    end_date: date,
    sources: list[str] | tuple[str, ...] | None = None,
    seeds_path: Path | None = None,
    max_symbols_for_text: int | None = None,
    max_cctv_days: int = 30,
    fetch_pdfs: bool = False,
    progress_cb=None,
) -> dict:
    """Ingest point-in-time verified documents into a frozen SQLite FTS5 research corpus."""
    for k, v in data_proxy_env().items():
        os.environ[k] = v

    cutoff = datetime.combine(end_date, dt_time.max, SHANGHAI)
    enabled = list(
        sources
        or (
            "arxiv",
            "semantic_scholar",
            "openreview",
            "github",
            "cninfo_announcements",
            "akshare_news",
            "akshare_reports",
            "alternative_news_cctv",
        )
    )
    seeds = dict(DEFAULT_CORPUS_SEEDS)
    if seeds_path is not None:
        custom = yaml.safe_load(Path(seeds_path).read_text(encoding="utf-8")) or {}
        if isinstance(custom, dict):
            seeds.update(custom)

    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    audit: dict[str, dict] = {s: {"ingested": 0, "errors": 0} for s in enabled}
    target_symbols = list(symbols)[:max_symbols_for_text] if max_symbols_for_text else list(symbols)

    with CorpusWriter(db_path) as writer:
        # 1. Academic & open-code seeded sources
        for src in ("arxiv", "semantic_scholar", "openreview", "github", "duckduckgo"):
            if src not in enabled:
                continue
            queries = seeds.get(src) or []
            notify(f"Corpus ingest [{src}]: {len(queries)} seed queries...")
            for q in queries:
                try:
                    docs, _ = research_sources.collect(src, q, cutoff)
                except Exception:
                    audit[src]["errors"] += 1
                    continue
                for doc in docs:
                    if not research_visible(doc.get("available_at"), cutoff):
                        continue
                    fulltext = None
                    if fetch_pdfs and src in {"arxiv", "semantic_scholar"} and str(doc.get("version", "")).endswith("v1"):
                        try:
                            fulltext = research_sources.paper_text(doc["version"])
                        except Exception:
                            fulltext = None
                    writer.upsert_document(
                        source=src,
                        title=doc["title"],
                        abstract=doc["abstract"],
                        version=doc["version"],
                        url=doc.get("url") or doc.get("evidence") or doc["version"],
                        available_at=doc["available_at"],
                        authors=doc.get("authors"),
                        evidence=doc.get("evidence"),
                        mime=doc.get("mime"),
                        truncated=bool(doc.get("truncated", False)),
                        fulltext=fulltext,
                    )
                    audit[src]["ingested"] += 1
            writer.commit()

        # 2. Symbol-level financial sources (CNINFO announcements, EastMoney news & reports)
        for src in ("cninfo_announcements", "akshare_news", "akshare_reports"):
            if src not in enabled:
                continue
            notify(f"Corpus ingest [{src}]: {len(target_symbols)} symbols...")
            for sym in target_symbols:
                try:
                    if src == "cninfo_announcements":
                        docs, _ = web_research.announcements((sym, start_date.isoformat()), cutoff)
                    else:
                        docs, _ = web_research.web_records(src, sym, cutoff)
                except Exception:
                    audit[src]["errors"] += 1
                    continue
                for doc in docs:
                    if not research_visible(doc.get("available_at"), cutoff):
                        continue
                    fulltext = None
                    ft_sha = None
                    if fetch_pdfs and src == "cninfo_announcements" and doc.get("url"):
                        try:
                            fulltext, ft_sha = web_research.download_pdf(doc["url"])
                        except Exception:
                            fulltext, ft_sha = None, None
                    writer.upsert_document(
                        source=src,
                        symbol=sym,
                        title=doc["title"],
                        abstract=doc["abstract"],
                        version=doc["version"],
                        url=doc["url"],
                        available_at=doc["available_at"],
                        evidence=doc.get("evidence"),
                        mime=doc.get("mime"),
                        truncated=bool(doc.get("truncated", False)),
                        fulltext=fulltext,
                        fulltext_sha256=ft_sha,
                    )
                    audit[src]["ingested"] += 1
            writer.commit()

        # 3. CCTV evening news (bounded trailing calendar days up to end_date)
        if "alternative_news_cctv" in enabled and max_cctv_days > 0:
            total_span = (end_date - start_date).days + 1
            n_days = min(total_span, max_cctv_days)
            notify(f"Corpus ingest [alternative_news_cctv]: {n_days} broadcast days...")
            for offset in range(n_days):
                day = end_date - timedelta(days=offset)
                day_iso = day.isoformat()
                try:
                    docs, _ = web_research.cctv_records((day_iso, ""), cutoff)
                except Exception:
                    audit["alternative_news_cctv"]["errors"] += 1
                    continue
                for doc in docs:
                    if not research_visible(doc.get("available_at"), cutoff):
                        continue
                    writer.upsert_document(
                        source="alternative_news_cctv",
                        broadcast_date=day_iso,
                        title=doc["title"],
                        abstract=doc["abstract"],
                        version=doc["version"],
                        url=doc["url"],
                        available_at=doc["available_at"],
                        evidence=doc.get("evidence"),
                        mime=doc.get("mime"),
                        truncated=bool(doc.get("truncated", False)),
                    )
                    audit["alternative_news_cctv"]["ingested"] += 1
            writer.commit()

        counts = writer.finalize()

    entry = FileEntry(sha256=sha256_file(db_path), bytes=db_path.stat().st_size, rows=sum(counts.values()))
    atomic_write_json(db_path.parent / "corpus_audit.json", {"counts": counts, "audit": audit})
    return {
        "file_entry": entry,
        "sources": sorted(counts.keys()),
        "docs_count": sum(counts.values()),
        "audit": audit,
    }
