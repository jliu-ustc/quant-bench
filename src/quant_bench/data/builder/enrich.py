"""Incremental point-in-time corpus enrichment for arXiv, OpenReview (authenticated), and multi-year GitHub SWH."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

from quant_bench.data import research_sources
from quant_bench.data.akshare_skill import data_proxy_env
from quant_bench.data.papers.search_papers_by_openreview import (
    OpenReviewAuthError,
    search_papers_by_openreview,
)
from quant_bench.data.policy import SHANGHAI, research_visible
from quant_bench.data.snapshot.corpus import ARXIV_ID, CorpusWriter, make_doc_id
from quant_bench.data.snapshot.schema import (
    FileEntry,
    atomic_write_json,
    compute_snapshot_sha256,
    sha256_file,
)
from quant_bench.data.snapshot.verify import verify_snapshot

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
SWH_API = "https://archive.softwareheritage.org/api/1"
SHA_RE = re.compile(r"[0-9a-f]{40}")

DEFAULT_ARXIV_QUERIES = [
    ("cat:q-fin.PM", 120),
    ("cat:q-fin.TR", 120),
    ("cat:q-fin.ST", 100),
    ("cat:q-fin.CP", 80),
    ('all:"alpha factor" OR all:"formulaic alpha"', 80),
    ('all:"stock return prediction" OR all:"cross-sectional return"', 80),
    ('all:"portfolio optimization" AND (all:"transaction cost" OR all:"shrinkage" OR all:"turnover")', 80),
    ('all:"quantitative trading" AND (all:"machine learning" OR all:"deep learning" OR all:"LLM")', 80),
    ('all:"China A-share" OR all:"CSI 300" OR all:"CSI 500"', 60),
    ('all:"empirical asset pricing" AND all:"machine learning"', 60),
]

DEFAULT_OPENREVIEW_QUERIES = [
    "portfolio optimization",
    "stock return prediction",
    "stock price prediction",
    "alpha factor",
    "quantitative trading",
    "financial time series",
    "asset pricing",
    "market microstructure",
    "limit order book",
    "factor model finance",
    "covariance shrinkage",
    "risk parity",
    "transaction costs portfolio",
    "algorithmic trading",
    "financial forecasting",
    "cross-sectional stock",
    "reinforcement learning trading",
    "large language model finance",
    "earnings call financial",
    "tabular gradient boosting",
    "regime switching finance",
    "volatility forecasting",
    "multi-asset allocation",
    "backtesting overfitting",
]

DEFAULT_GITHUB_TARGETS: dict[str, list[str]] = {
    "microsoft/qlib": [
        "qlib/contrib/data/handler.py",
        "qlib/contrib/data/loader.py",
        "qlib/contrib/strategy/signal_strategy.py",
        "qlib/contrib/strategy/optimizer/optimizer.py",
        "qlib/contrib/model/gbdt.py",
        "qlib/data/ops.py",
        "qlib/backtest/exchange.py",
        "qlib/backtest/account.py",
    ],
    "AI4Finance-Foundation/FinRL": [
        "finrl/meta/env_stock_trading/env_stocktrading.py",
        "finrl/meta/preprocessor/preprocessors.py",
        "finrl/agents/portfolio_optimization/models.py",
        "finrl/config.py",
    ],
    "robertmartin8/PyPortfolioOpt": [
        "pypfopt/efficient_frontier/efficient_frontier.py",
        "pypfopt/risk_models.py",
        "pypfopt/expected_returns.py",
        "pypfopt/black_litterman.py",
        "pypfopt/hierarchical_portfolio.py",
        "pypfopt/objective_functions.py",
    ],
    "quantopian/alphalens": [
        "alphalens/performance.py",
        "alphalens/utils.py",
        "alphalens/tears.py",
    ],
    "stefan-jansen/machine-learning-for-trading": [
        "README.md",
        "04_alpha_factor_research/00_data/README.md",
        "05_strategy_evaluation/README.md",
    ],
    "polakowo/vectorbt": [
        "vectorbt/portfolio/base.py",
        "vectorbt/returns/accessors.py",
    ],
}

DEFAULT_GITHUB_CUTOFF_YEARS = (2021, 2022, 2023, 2024, 2025, 2026)


def _apply_proxy_env() -> None:
    for k, v in data_proxy_env().items():
        os.environ[k] = v


def _existing_doc_ids(db_path: Path) -> set[str]:
    if not db_path.is_file():
        return set()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        return {r[0] for r in conn.execute("SELECT doc_id FROM documents").fetchall()}
    finally:
        conn.close()


def _arxiv_search_ids(search_query: str, max_results: int) -> list[str]:
    """Fetch modern numeric arXiv IDs via official Atom API pagination with arXiv 3.2s pacing."""
    ids: list[str] = []
    batch = 50
    for start in range(0, max_results, batch):
        take = min(batch, max_results - start)
        resp = None
        for attempt in range(1, 4):
            try:
                r = requests.get(
                    ARXIV_API_URL,
                    params={
                        "search_query": search_query,
                        "start": start,
                        "max_results": take,
                        "sortBy": "relevance",
                        "sortOrder": "descending",
                    },
                    timeout=(10, 35),
                    headers={"User-Agent": "quant-bench-snapshot-builder/1.0"},
                )
                if r.status_code in (429, 500, 502, 503):
                    time.sleep(4.0 * attempt)
                    continue
                r.raise_for_status()
                resp = r
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(4.0 * attempt)
        if resp is None:
            break
        root = ET.fromstring(resp.content)
        entries = root.findall("atom:entry", ATOM_NS)
        if not entries:
            break
        for entry in entries:
            id_el = entry.find("atom:id", ATOM_NS)
            if id_el is None or not id_el.text:
                continue
            raw = id_el.text.strip().rsplit("/", 1)[-1]
            clean = re.sub(r"v\d+$", "", raw)
            if ARXIV_ID.fullmatch(clean):
                ids.append(clean)
        if len(entries) < take:
            break
        time.sleep(3.2)
    return list(dict.fromkeys(ids))


def _verified_arxiv_v1(
    identifier: str,
    cutoff: datetime,
    announced_cache: dict[tuple[str, str], set[str]],
) -> dict | None:
    """Exact same v1 + monthly announcement list verification as research_sources.arxiv_record, with unbounded cache."""
    match = ARXIV_ID.fullmatch(identifier or "")
    if not match:
        return None
    year, month = 2000 + int(match[1]), int(match[2])
    visible = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=ZoneInfo("America/New_York"))
    if visible > cutoff:
        return None
    version = identifier + "v1"
    url = "https://arxiv.org/abs/" + version
    page = requests.get(url, timeout=(6, 15), headers={"User-Agent": "quant-bench-snapshot-builder/1.0"})
    page.raise_for_status()
    soup = BeautifulSoup(page.content, "html.parser")
    subject = soup.select_one(".primary-subject")
    title = soup.select_one("h1.title")
    abstract = soup.select_one("blockquote.abstract")
    version_label = soup.select_one(".submission-history strong")
    if not all((subject, title, abstract, version_label)):
        return None
    if (
        page.url != url
        or version_label.find("a")
        or version_label.get_text(strip=True) != "[v1]"
    ):
        return None
    cat_match = re.search(r"\(([a-zA-Z.-]+)\)$", subject.get_text(strip=True))
    if not cat_match:
        return None
    cat = cat_match[1]
    ym = f"{year}-{month:02}"
    cache_key = (cat, ym)
    if cache_key not in announced_cache:
        list_resp = requests.get(
            f"https://arxiv.org/list/{cat}/{ym}",
            params={"show": 2000},
            timeout=(8, 25),
            headers={"User-Agent": "quant-bench-snapshot-builder/1.0"},
        )
        list_resp.raise_for_status()
        list_soup = BeautifulSoup(list_resp.content, "html.parser")
        announced_cache[cache_key] = {a.get("href") for a in list_soup.select("dt a[href]")}
    if "/abs/" + identifier not in announced_cache[cache_key]:
        return None
    for field in (title, abstract):
        descriptor = field.select_one(".descriptor")
        if descriptor:
            descriptor.decompose()
    return dict(
        title=title.get_text(" ", strip=True),
        abstract=abstract.get_text(" ", strip=True),
        version=version,
        url=url,
        available_at=visible.isoformat(),
        arxiv_id=identifier,
        evidence=f"https://arxiv.org/list/{cat}/{ym}",
        authors=[a.get_text(strip=True) for a in soup.select(".authors a")],
    )


def _ingest_arxiv_bulk(
    writer: CorpusWriter,
    existing_ids: set[str],
    cutoff: datetime,
    *,
    max_papers: int = 500,
    fetch_pdfs: bool = False,
    progress_cb=None,
) -> dict:
    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    candidate_ids: list[str] = []
    for q_idx, (query, limit) in enumerate(DEFAULT_ARXIV_QUERIES):
        if q_idx > 0:
            time.sleep(3.2)
        try:
            found = _arxiv_search_ids(query, limit)
            candidate_ids.extend(found)
            notify(f"arXiv query {q_idx + 1}/{len(DEFAULT_ARXIV_QUERIES)} -> {len(found)} IDs")
        except Exception as exc:
            notify(f"arXiv search warning ({query[:32]}): {type(exc).__name__}")
    unique_ids = list(dict.fromkeys(candidate_ids))
    notify(f"arXiv collected {len(unique_ids)} candidate IDs; verifying up to {max_papers} v1 papers...")

    announced_cache: dict[tuple[str, str], set[str]] = {}
    ingested = 0
    skipped = 0
    errors = 0

    for idx, ident in enumerate(unique_ids, start=1):
        if ingested >= max_papers:
            break
        version = ident + "v1"
        url = "https://arxiv.org/abs/" + version
        if make_doc_id("arxiv", version, url) in existing_ids:
            skipped += 1
            continue
        try:
            rec = _verified_arxiv_v1(ident, cutoff, announced_cache)
            if not rec or not research_visible(rec["available_at"], cutoff):
                continue
            fulltext = None
            if fetch_pdfs:
                try:
                    fulltext = research_sources.paper_text(rec["version"])
                except Exception:
                    fulltext = None
            doc_id = writer.upsert_document(
                source="arxiv",
                title=rec["title"],
                abstract=rec["abstract"],
                version=rec["version"],
                url=rec["url"],
                available_at=rec["available_at"],
                authors=rec.get("authors"),
                evidence=rec.get("evidence"),
                fulltext=fulltext,
            )
            existing_ids.add(doc_id)
            ingested += 1
            if ingested % 25 == 0:
                writer.commit()
                notify(f"arXiv verified {ingested}/{max_papers} (checked {idx}/{len(unique_ids)}, monthly-cache={len(announced_cache)})")
            time.sleep(0.25)
        except Exception:
            errors += 1
            if errors % 15 == 0:
                time.sleep(2.0)

    writer.commit()
    notify(f"arXiv bulk done: ingested={ingested}, skipped={skipped}, errors={errors}")
    return {"ingested": ingested, "skipped": skipped, "errors": errors, "candidates": len(unique_ids)}


def _ingest_openreview_bulk(
    writer: CorpusWriter,
    existing_ids: set[str],
    cutoff: datetime,
    *,
    per_query: int = 25,
    progress_cb=None,
) -> dict:
    from quant_bench.data.papers.search_papers_by_openreview import (
        OPENREVIEW_DEFAULT_VENUES,
        _eligible,
        _openreview_clients,
        _or_note_to_paper,
    )

    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    notify(f"OpenReview single-login sweep: {len(DEFAULT_OPENREVIEW_QUERIES)} topics (limit={per_query}/topic)...")
    ingested = 0
    skipped = 0
    errors = 0
    auth_errors = 0
    try:
        v2, v1 = _openreview_clients()
    except OpenReviewAuthError:
        notify("OpenReview authentication unavailable; skipping OpenReview sweep.")
        return {"ingested": 0, "skipped": 0, "errors": 0, "auth_errors": 1}

    allowed = set(OPENREVIEW_DEFAULT_VENUES)
    seen_urls: set[str] = set()

    for idx, query in enumerate(DEFAULT_OPENREVIEW_QUERIES, start=1):
        words = query.casefold().split()
        found_for_q = 0
        for client in (v2, v1):
            try:
                notes = client.search_notes(term=query, source="forum", limit=100)
            except Exception:
                errors += 1
                continue
            for note in notes:
                if found_for_q >= per_query:
                    break
                row = _or_note_to_paper(note, allowed)
                if not _eligible(row, words, 2016, cutoff.year, cutoff) or row["url"] in seen_urls:
                    continue
                try:
                    original = client.get_note(note.id)
                except Exception:
                    errors += 1
                    continue
                verified = _or_note_to_paper(original, allowed)
                if not (original.id == note.id and _eligible(verified, words, 2016, cutoff.year, cutoff)):
                    continue
                seen_urls.add(verified["url"])
                rec = research_sources.openreview_record(verified, cutoff)
                if not rec or not research_visible(rec["available_at"], cutoff):
                    continue
                url = verified["url"]
                if make_doc_id("openreview", rec["version"], url) in existing_ids:
                    skipped += 1
                    found_for_q += 1
                    continue
                doc_id = writer.upsert_document(
                    source="openreview",
                    title=rec["title"],
                    abstract=rec["abstract"],
                    version=rec["version"],
                    url=url,
                    available_at=rec["available_at"],
                    authors=rec.get("authors"),
                    evidence=url,
                )
                existing_ids.add(doc_id)
                ingested += 1
                found_for_q += 1
            time.sleep(0.5)
        writer.commit()
        if idx % 6 == 0 or idx == len(DEFAULT_OPENREVIEW_QUERIES):
            notify(f"OpenReview topics {idx}/{len(DEFAULT_OPENREVIEW_QUERIES)}: ingested={ingested}, skipped={skipped}, errors={errors}")
        time.sleep(0.8)

    return {"ingested": ingested, "skipped": skipped, "errors": errors, "auth_errors": auth_errors}


def _fetch_swh_visits(repo: str) -> list[dict]:
    origin = f"https://github.com/{repo}"
    all_visits: list[dict] = []
    before = None
    for _ in range(10):
        params = {"per_page": 100}
        if before is not None:
            params["last_visit"] = before
        resp = requests.get(f"{SWH_API}/origin/{origin}/visits/", params=params, timeout=(8, 15))
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        visits = resp.json()
        if not visits:
            break
        all_visits.extend(visits)
        if len(visits) < 100 or before == visits[-1]["visit"]:
            break
        before = visits[-1]["visit"]
    return [
        v
        for v in all_visits
        if v.get("origin") == origin
        and v.get("status") == "full"
        and SHA_RE.fullmatch(v.get("snapshot") or "")
    ]


def _resolve_swh_head(snapshot_id: str) -> str | None:
    url = f"{SWH_API}/snapshot/{snapshot_id}/"
    branch = "HEAD"
    for _ in range(4):
        resp = requests.get(url, params={"branches_from": branch, "branches_count": 1}, timeout=(8, 15))
        resp.raise_for_status()
        branches = resp.json().get("branches") or {}
        entry = branches.get(branch)
        if not entry:
            return None
        branch = entry["target"]
        if entry["target_type"] == "revision" and SHA_RE.fullmatch(branch):
            return branch
        if entry["target_type"] != "alias":
            return None
    return None


def _ingest_github_multiyear(
    writer: CorpusWriter,
    existing_ids: set[str],
    end_date: date,
    *,
    cutoff_years: tuple[int, ...] = DEFAULT_GITHUB_CUTOFF_YEARS,
    progress_cb=None,
) -> dict:
    def notify(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    notify(f"GitHub SWH multi-year ingest: {len(DEFAULT_GITHUB_TARGETS)} repos x years {list(cutoff_years)}...")
    ingested = 0
    skipped = 0
    errors = 0

    end_dt = datetime.combine(end_date, dt_time.max, SHANGHAI)
    cutoffs = sorted(
        {
            min(datetime(yr, 12, 31, 23, 59, 59, tzinfo=SHANGHAI), end_dt)
            for yr in cutoff_years
            if yr <= end_date.year
        }
    )

    for repo, paths in DEFAULT_GITHUB_TARGETS.items():
        try:
            visits = _fetch_swh_visits(repo)
        except Exception as exc:
            notify(f"GitHub SWH visits warning ({repo}): {type(exc).__name__}")
            errors += 1
            continue
        if not visits:
            continue

        # Pick distinct historical snapshots across annual cutoffs
        chosen_by_snap: dict[str, dict] = {}
        for cut in cutoffs:
            eligible = [v for v in visits if datetime.fromisoformat(v["date"]) <= cut]
            if not eligible:
                continue
            best = max(eligible, key=lambda v: v["date"])
            chosen_by_snap.setdefault(best["snapshot"], best)

        # Resolve unique HEAD commits
        commits: dict[str, tuple[str, str]] = {}  # commit_sha -> (visit_date, snapshot_id)
        for snap_id, visit in chosen_by_snap.items():
            try:
                sha = _resolve_swh_head(snap_id)
                if sha and sha not in commits:
                    commits[sha] = (visit["date"], snap_id)
            except Exception:
                errors += 1
                continue

        for commit_sha, (visit_date, snap_id) in commits.items():
            for path in paths:
                title = f"{repo}/{path}"
                raw_url = f"https://raw.githubusercontent.com/{repo}/{commit_sha}/{quote(path)}"
                if make_doc_id("github", commit_sha, raw_url) in existing_ids:
                    skipped += 1
                    continue
                try:
                    r = requests.get(raw_url, stream=True, timeout=(6, 15), allow_redirects=False)
                    with r:
                        if r.status_code == 404:
                            continue
                        r.raise_for_status()
                        content = bytearray()
                        for block in r.iter_content(16384):
                            content.extend(block)
                            if len(content) > 256 * 1024:
                                raise ValueError("code file too large")
                    text = content.decode("utf-8")
                    doc_id = writer.upsert_document(
                        source="github",
                        title=title,
                        abstract=text,
                        version=commit_sha,
                        url=raw_url,
                        available_at=visit_date,
                        evidence=snap_id,
                        mime="text/plain",
                    )
                    existing_ids.add(doc_id)
                    ingested += 1
                except Exception:
                    errors += 1
        writer.commit()
        notify(f"GitHub SWH [{repo}]: {len(commits)} historical commits archived (total ingested={ingested})")

    return {"ingested": ingested, "skipped": skipped, "errors": errors}


def enrich_snapshot_corpus(
    snapshot_dir: str | Path,
    *,
    sources: tuple[str, ...] = ("arxiv", "openreview", "github"),
    max_arxiv: int = 500,
    openreview_per_query: int = 25,
    fetch_arxiv_pdfs: bool = False,
    progress_cb=None,
) -> dict:
    """Incrementally enrich research_corpus.sqlite inside an existing snapshot and refresh manifest SHA-256."""
    _apply_proxy_env()
    root = Path(snapshot_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"snapshot manifest.json not found under {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    end_date = date.fromisoformat(manifest["coverage"]["last_date"])
    cutoff = datetime.combine(end_date, dt_time.max, SHANGHAI)
    db_path = root / "research" / "research_corpus.sqlite"
    existing_ids = _existing_doc_ids(db_path)

    stats: dict[str, dict] = {}
    with CorpusWriter(db_path) as writer:
        if "arxiv" in sources:
            stats["arxiv"] = _ingest_arxiv_bulk(
                writer, existing_ids, cutoff, max_papers=max_arxiv, fetch_pdfs=fetch_arxiv_pdfs, progress_cb=progress_cb
            )
        if "openreview" in sources:
            stats["openreview"] = _ingest_openreview_bulk(
                writer, existing_ids, cutoff, per_query=openreview_per_query, progress_cb=progress_cb
            )
        if "github" in sources:
            stats["github"] = _ingest_github_multiyear(
                writer, existing_ids, end_date, progress_cb=progress_cb
            )
        counts = writer.finalize()

    # Update corpus_audit.json
    audit_path = root / "research" / "corpus_audit.json"
    prev_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    prev_audit["counts"] = counts
    prev_audit.setdefault("enrich_runs", []).append(
        {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "sources": list(sources), "stats": stats}
    )
    atomic_write_json(audit_path, prev_audit)

    # Refresh manifest.json checksums
    total_docs = sum(counts.values())
    manifest["files"]["research/research_corpus.sqlite"] = FileEntry(
        sha256=sha256_file(db_path), bytes=db_path.stat().st_size, rows=total_docs
    ).model_dump(mode="json")
    manifest["coverage"]["research_sources"] = sorted(counts.keys())
    manifest["coverage"]["research_docs_count"] = total_docs
    manifest["snapshot_sha256"] = compute_snapshot_sha256(manifest["files"])
    atomic_write_json(manifest_path, manifest)

    verified = verify_snapshot(root, check_qlib=False, check_reconciliation=False)
    return {
        "snapshot_id": manifest["snapshot_id"],
        "snapshot_sha256": manifest["snapshot_sha256"],
        "enrich_stats": stats,
        "corpus_counts": counts,
        "total_documents": total_docs,
        "verified_corpus": verified["checks"].get("research_corpus"),
    }
