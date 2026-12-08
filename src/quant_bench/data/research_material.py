"""Per-run, cutoff-checked material shared by Pi and MCP."""
import json
import os
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta

from ..contracts import CandidateError, DataUnavailable
from ..report import fingerprint
from .akshare_skill import data_proxy_env
from .papers.postprocess import dedup, rank
from .policy import research_as_of, research_visible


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
        result = subprocess.run([sys.executable, "-m", "quant_bench.data.research_sources"],
                                input=json.dumps([source, query, cutoff.isoformat()]),
                                env={**child_env(source), **data_proxy_env()},
                                capture_output=True, text=True, check=True, timeout=seconds)
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return [], "timeout"
    except (subprocess.CalledProcessError, ValueError):
        return [], "unavailable"


SOURCE_GUIDANCE = {
    "arxiv": "Research papers on arXiv. Search first versions by keyword or ID. Frozen collections also search indexed full text and support legacy IDs. Use read_research with part='fulltext' to read available text.",
    "semantic_scholar": "Research papers indexed by Semantic Scholar. Search by keywords.",
    "openreview": "Public paper submissions on OpenReview. Search by keywords.",
    "github": "Historical repository files on GitHub. Use 'owner/repo path/to/file'.",
    "cninfo_announcements": "Company announcements filed with CNINFO. Use a task stock symbol followed by optional keywords. You may set start_date (YYYY-MM-DD).",
    "akshare_news": "Stock news from AKShare. Use a task stock symbol followed by optional keywords.",
    "akshare_reports": "Equity research reports from AKShare. Use a task stock symbol followed by optional keywords.",
    "alternative_news_cctv": "CCTV evening news transcripts. Use the broadcast date (YYYY-MM-DD) followed by optional keywords.",
    "duckduckgo": "Publisher-dated articles found via DuckDuckGo. Search by keywords.",
}


def research_guidance(sources):
    lines = [
        "Optional research sources",
        "You may consult any of the sources listed below. Choose whether they are useful for your factor, strategy, or model.",
        "Call search_research(query=..., source=...) to find material. Pass a returned result_id to read_research(result_id=...) to read that version.",
        "as_of is the decision date in Asia/Shanghai. Only material available by the end of the previous calendar day is visible. Omitting as_of uses the task's research cutoff.",
    ]
    lines.extend(f"- {source}: {SOURCE_GUIDANCE[source]}" for source in sources)
    return "\n".join(lines)


class Materials:
    def __init__(self, task, event, deadline):
        self.task = task
        self.event = event
        self.deadline = deadline
        self.documents = {}
        self.pages = {}
        self.fulltext = {}

    def _search_source(self, source, query, cutoff):
        rows, status = [], "timeout"
        for attempt, delay in enumerate((0, *RETRY_DELAYS), start=1):
            if delay:
                if self.deadline - time.monotonic() <= delay:
                    break
                time.sleep(delay)
            started = time.monotonic()
            seconds = min(60, self.deadline - started)
            if seconds <= 0:
                break
            rows, status = retrieve(source, query, cutoff, seconds)
            if source in RETRY_STATUSES:
                self.event("research_attempt", query_hash=fingerprint(query), source=source,
                           cutoff=cutoff.isoformat(), attempt=attempt, status=status,
                           seconds=round(time.monotonic() - started, 3))
            if status not in RETRY_STATUSES.get(source, ()):
                break
        return rows, status

    def search(self, query, source=None, as_of=None, offset=0, start_date=None):
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 240:
            raise CandidateError("invalid research query")
        if type(offset) is not int or offset < 0:
            raise CandidateError("invalid research offset")
        sources = self.task.research_sources
        if source is not None:
            if source not in sources:
                raise CandidateError("research source disabled")
            if source in {"akshare_news", "akshare_reports", "cninfo_announcements"} and query.split()[0] not in self.task.universe:
                raise CandidateError("use a task symbol followed by optional keywords")
            sources = (source,)
        else:
            sources = tuple(s for s in sources if s in {"arxiv", "semantic_scholar", "openreview"})
        cutoff = research_as_of(self.task, as_of)
        query = query.strip()
        if source == "cninfo_announcements":
            try:
                start = date.fromisoformat(start_date) if start_date is not None else cutoff.date() - timedelta(days=364)
            except (TypeError, ValueError) as exc:
                raise CandidateError("invalid announcement interval") from exc
            if start > cutoff.date():
                raise CandidateError("invalid announcement interval")
            query = (query, start.isoformat())
        elif start_date is not None:
            raise CandidateError("start_date requires cninfo_announcements")
        if source == "alternative_news_cctv":
            day, *words = query.split(maxsplit=1)
            try:
                broadcast = date.fromisoformat(day)
            except ValueError as exc:
                raise CandidateError("use a CCTV broadcast date YYYY-MM-DD followed by optional keywords") from exc
            if day != broadcast.isoformat() or broadcast > cutoff.date():
                raise CandidateError("use a CCTV date YYYY-MM-DD on or before the research cutoff")
            query = (day, words[0] if words else "")
        key = (query, sources, cutoff)
        if offset and key not in self.pages:
            raise CandidateError("search from offset zero first")
        if not offset:
            if time.monotonic() >= self.deadline:
                raise CandidateError("research time exhausted")
            groups, status = {}, {}
            with ThreadPoolExecutor(max_workers=max(1, len(sources))) as pool:
                pending = {s: pool.submit(self._search_source, s, query, cutoff) for s in sources}
                for s, future in pending.items():
                    rows, status[s] = future.result()
                    groups[s] = [r for r in rows if research_visible(r.get("available_at"), cutoff)]
            if source in {"duckduckgo", "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv"}:
                # Distinct articles and reports can share a title.
                papers = sorted(groups[source], key=lambda p: (datetime.fromisoformat(p["available_at"]), p["url"]),
                                reverse=True)
            else:
                papers, _ = rank(sorted(dedup(groups), key=lambda p: p["version"]), [query])
            entries = []
            for paper in papers:
                handle = uuid.uuid4().hex
                text = paper["abstract"]
                metadata = {k: paper[k] for k in ("title", "version", "available_at", "source", "authors", "evidence", "url", "truncated")
                            if k in paper}
                self.documents[handle] = (metadata, text, cutoff)
                self.event("research_document", result_id=handle, source=paper["source"],
                           version=paper["version"], cutoff=cutoff.isoformat(), available_at=paper["available_at"],
                           sha256=fingerprint([metadata, text]))
                entries.append(dict(metadata, result_id=handle, preview=text[:320]))
            self.pages[key] = (entries, status)
        entries, status = self.pages[key]
        self.event("research_search", query_hash=fingerprint(query), cutoff=cutoff.isoformat(),
                   sources=status, count=len(entries), offset=offset)
        return {"results": entries[offset:offset+5], "sources": status, "cutoff": cutoff.isoformat(),
                "next_offset": offset + 5 if offset + 5 < len(entries) else None}

    def read(self, result_id, offset=0, part="text", as_of=None):
        if not isinstance(result_id, str) or result_id not in self.documents:
            raise CandidateError("unknown research result")
        if type(offset) is not int or offset < 0:
            raise CandidateError("invalid research offset")
        metadata, text, cutoff = self.documents[result_id]
        cutoff = min(cutoff, research_as_of(self.task, as_of))
        if not research_visible(metadata.get("available_at"), cutoff):
            raise CandidateError("invalid research cutoff")
        if metadata["source"] == "cninfo_announcements" and part in {"text", "fulltext"}:
            if result_id not in self.fulltext:
                seconds = min(60, self.deadline - time.monotonic())
                if seconds <= 0:
                    raise CandidateError("research time exhausted")
                content, status = retrieve("cninfo_pdf", metadata["url"], cutoff, seconds)
                self.event("research_fulltext", result_id=result_id, version=metadata["version"], status=status,
                           sha256=content[1] if status == "ok" else None)
                if status != "ok":
                    raise DataUnavailable("announcement PDF unavailable")
                self.fulltext[result_id] = content
            text, digest = self.fulltext[result_id]
            metadata = dict(metadata, pdf_sha256=digest)
        elif part == "fulltext" and metadata["source"] in {"arxiv", "semantic_scholar"}:
            if result_id not in self.fulltext:
                seconds = min(60, self.deadline - time.monotonic())
                if seconds <= 0:
                    raise CandidateError("research time exhausted")
                content, status = retrieve("arxiv_pdf", metadata["version"], cutoff, seconds)
                self.event("research_fulltext", result_id=result_id, version=metadata["version"], status=status,
                           sha256=fingerprint(content) if status == "ok" else None)
                if status != "ok":
                    raise DataUnavailable("versioned PDF unavailable")
                self.fulltext[result_id] = content
            text = self.fulltext[result_id]
        elif part != "text":
            raise CandidateError("unavailable research part")
        end = offset + 4096
        return dict(metadata, result_id=result_id, text=text[offset:end], next_offset=end if end < len(text) else None)
