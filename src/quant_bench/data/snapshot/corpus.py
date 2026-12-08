"""Frozen point-in-time research corpus backed by read-only SQLite + FTS5 + compressed fulltext."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
import zlib
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit

from quant_bench.contracts import CandidateError, DataConflict, DataUnavailable
from quant_bench.data.papers.postprocess import dedup, rank
from quant_bench.data.policy import SHANGHAI, research_as_of, research_visible
from quant_bench.data.snapshot.schema import dt_to_utc_us, iso_to_utc_us, tokenize_bilingual
from quant_bench.report import fingerprint

ARXIV_ID = re.compile(r"(\d{2})(0[1-9]|1[0-2])\.\d{4,5}")
GITHUB_QUERY = re.compile(r"([\w.-]+/[\w.-]+) ([\w./+-]+)", re.ASCII)
MAX_TEXT = 250_000

RESEARCH_SOURCES = {
    "papers": ("arxiv", "openreview", "semantic_scholar"),
    "news": ("akshare_news", "alternative_news_cctv"),
    "announcements": ("cninfo_announcements",),
    "reports": ("akshare_reports",),
    "code": ("github",),
    "web": ("duckduckgo",),
}

CORPUS_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    rowid           INTEGER PRIMARY KEY,
    doc_id          TEXT UNIQUE NOT NULL,
    source          TEXT NOT NULL,
    symbol          TEXT,
    broadcast_date  TEXT,
    title           TEXT NOT NULL,
    abstract        TEXT NOT NULL,
    authors_json    TEXT,
    version         TEXT NOT NULL,
    url             TEXT NOT NULL,
    evidence        TEXT,
    mime            TEXT,
    truncated       INTEGER NOT NULL DEFAULT 0,
    available_at    TEXT NOT NULL,
    available_at_us INTEGER NOT NULL,
    sha256          TEXT NOT NULL,
    search_tokens   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_docs_src_avail
    ON documents(source, available_at_us DESC);
CREATE INDEX IF NOT EXISTS idx_docs_src_sym_avail
    ON documents(source, symbol, available_at_us DESC);
CREATE INDEX IF NOT EXISTS idx_docs_src_bdate_avail
    ON documents(source, broadcast_date, available_at_us DESC);
CREATE INDEX IF NOT EXISTS idx_docs_src_title_avail
    ON documents(source, title, available_at_us DESC);
CREATE INDEX IF NOT EXISTS idx_docs_src_ver_avail
    ON documents(source, version, available_at_us DESC);

CREATE TABLE IF NOT EXISTS document_fulltext (
    doc_id          TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    fulltext_zlib   BLOB NOT NULL,
    fulltext_sha256 TEXT NOT NULL,
    char_length     INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    title,
    search_tokens,
    content='documents',
    content_rowid='rowid',
    tokenize='unicode61'
);
"""


def make_doc_id(source: str, version: str, url: str) -> str:
    return hashlib.sha256(f"{source}|{version}|{url}".encode("utf-8")).hexdigest()


def _matches_web_query(doc: dict, query: str) -> bool:
    if not query or not query.strip():
        return True
    text = (doc["title"] + " " + doc["abstract"]).casefold()
    host = (urlsplit(doc.get("url") or "").hostname or "").casefold()
    for word in query.casefold().split():
        if word.startswith("site:"):
            domain = word[5:]
            if host != domain and not host.endswith("." + domain):
                return False
        elif word == "filetype:pdf":
            if doc.get("mime") != "application/pdf":
                return False
        elif word.strip('"') not in text:
            return False
    return True


def _build_fts_query(raw_terms: str) -> str | None:
    """Convert raw user query into a safe SQLite FTS5 MATCH expression."""
    cleaned: list[str] = []
    for word in raw_terms.split():
        low = word.casefold()
        if low.startswith("site:") or low == "filetype:pdf":
            continue
        cleaned.append(word.strip('"'))
    tokenized = tokenize_bilingual(" ".join(cleaned))
    parts = [tok for tok in tokenized.split() if tok]
    if not parts:
        return None
    # Deduplicate preserving order, cap clauses for FTS safety
    unique = list(dict.fromkeys(parts))[:24]
    return " AND ".join('"' + tok.replace('"', '""') + '"' for tok in unique)


class CorpusWriter:
    """Offline builder writer for research_corpus.sqlite (stages on local /tmp for NFS/kataShared safety)."""

    def __init__(self, db_path: str | Path, *, fresh: bool = False):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._tmpdir = tempfile.TemporaryDirectory(prefix="qb-corpus-")
        self._work_path = Path(self._tmpdir.name) / "corpus.sqlite"
        if not fresh and self.db_path.is_file():
            shutil.copy2(self.db_path, self._work_path)
        self.conn = sqlite3.connect(str(self._work_path), uri=True)
        self.conn.execute("PRAGMA journal_mode = MEMORY;")
        self.conn.execute("PRAGMA synchronous = OFF;")
        self.conn.execute("PRAGMA foreign_keys = ON;")
        self.conn.executescript(CORPUS_DDL)
        if "parser" not in {r[1] for r in self.conn.execute("PRAGMA table_info(documents)")}:
            self.conn.execute("ALTER TABLE documents ADD COLUMN parser TEXT")
        self.conn.commit()
        self._published = False

    def __enter__(self) -> CorpusWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def copy_sources(self, source_db: Path, sources: tuple[str, ...]) -> None:
        """Copy selected records and compressed bodies from an immutable release."""
        uri = source_db.resolve().as_uri() + "?mode=ro&immutable=1"
        self.conn.execute("ATTACH DATABASE ? AS previous", (uri,))
        try:
            # Older releases have no parser column. Preserve IDs, timestamps and search tokens.
            previous = {r[1] for r in self.conn.execute("PRAGMA previous.table_info(documents)")}
            columns = ", ".join(
                r[1] for r in self.conn.execute("PRAGMA main.table_info(documents)")
                if r[1] in previous and r[1] != "rowid"
            )
            params = ", ".join("?" for _ in sources)
            with self.conn:
                self.conn.execute(
                    f"INSERT INTO main.documents ({columns}) SELECT {columns} FROM previous.documents "
                    f"WHERE source IN ({params}) ORDER BY rowid", sources,
                )
                self.conn.execute(
                    "INSERT INTO main.document_fulltext SELECT f.* FROM previous.document_fulltext f "
                    "JOIN main.documents d ON d.doc_id = f.doc_id"
                )
        finally:
            self.conn.execute("DETACH DATABASE previous")

    def upsert_document(
        self,
        *,
        source: str,
        title: str,
        abstract: str,
        version: str,
        url: str,
        available_at: str,
        symbol: str | None = None,
        broadcast_date: str | None = None,
        authors: list[str] | None = None,
        evidence: str | None = None,
        mime: str | None = None,
        parser: str | None = None,
        truncated: bool = False,
        sha256: str | None = None,
        fulltext: str | None = None,
        fulltext_sha256: str | None = None,
    ) -> str:
        avail_us = iso_to_utc_us(available_at)
        doc_id = make_doc_id(source, version, url)
        title_clean = str(title) if source == "arxiv" else str(title)[:400]
        abstract_clean = str(abstract)[:MAX_TEXT]
        doc_sha = sha256 or hashlib.sha256(
            json.dumps([source, version, url, title_clean, abstract_clean], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        search_tokens = tokenize_bilingual(title_clean + "\n" + abstract_clean[:8192])
        if source == "arxiv" and fulltext:
            # One posting per body term. Keep the original Markdown only in the compressed blob.
            search_tokens += " " + " ".join(dict.fromkeys(tokenize_bilingual(fulltext).split()))
        authors_json = json.dumps(list(authors), ensure_ascii=False) if authors is not None else None

        self.conn.execute(
            """
            INSERT INTO documents (
                doc_id, source, symbol, broadcast_date, title, abstract,
                authors_json, version, url, evidence, mime, truncated,
                available_at, available_at_us, sha256, search_tokens, parser
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                symbol=excluded.symbol,
                broadcast_date=excluded.broadcast_date,
                title=excluded.title,
                abstract=excluded.abstract,
                authors_json=excluded.authors_json,
                evidence=excluded.evidence,
                mime=excluded.mime,
                truncated=excluded.truncated,
                available_at=excluded.available_at,
                available_at_us=excluded.available_at_us,
                sha256=excluded.sha256,
                search_tokens=excluded.search_tokens,
                parser=excluded.parser
            """,
            (
                doc_id,
                source,
                symbol.lower() if symbol else None,
                broadcast_date,
                title_clean,
                abstract_clean,
                authors_json,
                version,
                url,
                evidence,
                mime,
                int(bool(truncated)),
                available_at,
                avail_us,
                doc_sha,
                search_tokens,
                parser,
            ),
        )
        if fulltext is not None:
            raw_bytes = fulltext.encode("utf-8")
            ft_sha = fulltext_sha256 or hashlib.sha256(raw_bytes).hexdigest()
            compressed = zlib.compress(raw_bytes, level=6)
            self.conn.execute(
                """
                INSERT INTO document_fulltext (doc_id, fulltext_zlib, fulltext_sha256, char_length)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    fulltext_zlib=excluded.fulltext_zlib,
                    fulltext_sha256=excluded.fulltext_sha256,
                    char_length=excluded.char_length
                """,
                (doc_id, compressed, ft_sha, len(fulltext)),
            )
        return doc_id

    def commit(self) -> None:
        self.conn.commit()

    def finalize(self) -> dict[str, int]:
        """Rebuild FTS5 index, analyze stats, compact DB, and atomically publish immutable-friendly SQLite file."""
        self.conn.execute("INSERT INTO documents_fts(documents_fts) VALUES('rebuild');")
        self.conn.commit()
        self.conn.execute("ANALYZE;")
        self.conn.execute("PRAGMA journal_mode = DELETE;")
        self.conn.execute("VACUUM;")
        counts = dict(
            self.conn.execute("SELECT source, COUNT(*) FROM documents GROUP BY source ORDER BY source").fetchall()
        )
        self.conn.commit()
        self.conn.close()
        self.conn = None
        tmp_dst = self.db_path.with_suffix(".sqlite.tmp")
        shutil.copyfile(self._work_path, tmp_dst)
        os.replace(tmp_dst, self.db_path)
        self._published = True
        return counts


class LocalResearchStore:
    """Read-only, zero-network, point-in-time research corpus query engine."""

    def __init__(self, sqlite_path: str | Path, *, max_cutoff: datetime | None = None):
        self.sqlite_path = Path(sqlite_path).resolve()
        if not self.sqlite_path.is_file():
            raise DataUnavailable(f"frozen research corpus missing: {self.sqlite_path}")
        self.max_cutoff = max_cutoff
        self._max_cutoff_us = dt_to_utc_us(max_cutoff) if max_cutoff is not None else None
        uri = f"file:{quote(str(self.sqlite_path))}?mode=ro&immutable=1"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def available_sources(self) -> list[str]:
        rows = self._conn.execute("SELECT DISTINCT source FROM documents ORDER BY source").fetchall()
        return [r[0] for r in rows]

    def document_count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def _effective_cutoff(self, cutoff: datetime) -> tuple[datetime, int]:
        if cutoff.tzinfo is None:
            raise CandidateError("invalid research cutoff")
        eff = min(cutoff, self.max_cutoff) if self.max_cutoff is not None else cutoff
        return eff, dt_to_utc_us(eff)

    def _row_to_doc(self, row: sqlite3.Row) -> dict:
        doc = {
            "doc_id": row["doc_id"],
            "source": row["source"],
            "title": row["title"],
            "abstract": row["abstract"],
            "version": row["version"],
            "url": row["url"],
            "available_at": row["available_at"],
            "sha256": row["sha256"],
        }
        if "parser" in row.keys() and row["parser"]:
            doc["parser"] = row["parser"]
        if row["authors_json"]:
            doc["authors"] = json.loads(row["authors_json"])
        if row["evidence"] is not None:
            doc["evidence"] = row["evidence"]
        if row["mime"] is not None:
            doc["mime"] = row["mime"]
        if row["truncated"]:
            doc["truncated"] = True
        return doc

    def search_source(self, source: str, query, cutoff: datetime, *, limit: int = 50) -> tuple[list[dict], str]:
        eff_cutoff, cutoff_us = self._effective_cutoff(cutoff)

        if source == "alternative_news_cctv":
            day, terms = query
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE source = ? AND broadcast_date = ? AND available_at_us <= ?
                ORDER BY available_at_us DESC, url DESC
                LIMIT ?
                """,
                (source, day, cutoff_us, limit),
            ).fetchall()
            if not rows:
                return [], "no_coverage"
            docs = [self._row_to_doc(r) for r in rows]
            docs = [d for d in docs if research_visible(d["available_at"], eff_cutoff) and _matches_web_query(d, terms)]
            return docs, "ok"

        if source == "cninfo_announcements":
            raw_query, start_iso = query
            symbol, *terms = raw_query.split()
            start_dt = datetime.combine(date.fromisoformat(start_iso), dt_time.min, SHANGHAI)
            start_us = dt_to_utc_us(start_dt)
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE source = ? AND symbol = ?
                  AND available_at_us >= ? AND available_at_us <= ?
                ORDER BY available_at_us DESC, url DESC
                LIMIT ?
                """,
                (source, symbol.lower(), start_us, cutoff_us, max(limit, 200)),
            ).fetchall()
            docs = []
            for r in rows:
                doc = self._row_to_doc(r)
                if not research_visible(doc["available_at"], eff_cutoff):
                    continue
                if all(t.casefold() in doc["title"].casefold() for t in terms):
                    docs.append(doc)
            return docs[:limit], "ok"

        if source in {"akshare_news", "akshare_reports"}:
            symbol, *keywords = query.split(maxsplit=1)
            terms = keywords[0] if keywords else ""
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE source = ? AND symbol = ? AND available_at_us <= ?
                ORDER BY available_at_us DESC, url DESC
                LIMIT ?
                """,
                (source, symbol.lower(), cutoff_us, max(limit, 200)),
            ).fetchall()
            if not rows:
                return [], "no_coverage"
            docs = []
            for r in rows:
                doc = self._row_to_doc(r)
                if research_visible(doc["available_at"], eff_cutoff) and _matches_web_query(doc, terms):
                    docs.append(doc)
            return docs[:limit], "ok"

        if source == "github":
            match = GITHUB_QUERY.fullmatch(query)
            if not match:
                return [], "ok"
            repo, path = match.groups()
            if any(part in {"", ".", ".."} for part in (repo + "/" + path).split("/")):
                return [], "ok"
            target_title = f"{repo}/{path}"
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE source = 'github' AND title = ? AND available_at_us <= ?
                ORDER BY available_at_us DESC
                LIMIT 1
                """,
                (target_title, cutoff_us),
            ).fetchall()
            docs = [self._row_to_doc(r) for r in rows]
            docs = [d for d in docs if research_visible(d["available_at"], eff_cutoff)]
            return docs, "ok"

        if source == "arxiv":
            query = re.sub(r"^arxiv:\s*", "", query, flags=re.I)
        identifier = re.fullmatch(r"([a-zA-Z][a-zA-Z.-]*/\d{7}|\d{4}\.\d{4,5})(v\d+)?", query) if source == "arxiv" else None
        if identifier:
            if identifier[2] not in (None, "v1"):
                return [], "ok"
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE source = 'arxiv' AND version = ? AND available_at_us <= ?
                LIMIT 1
                """,
                (identifier[1] + "v1", cutoff_us),
            ).fetchall()
            docs = [self._row_to_doc(r) for r in rows if research_visible(r["available_at"], eff_cutoff)]
            return docs, "ok"

        # FTS5-backed point-in-time search for arxiv, openreview, semantic_scholar, duckduckgo
        fts_expr = _build_fts_query(query)
        if fts_expr:
            rows = self._conn.execute(
                """
                SELECT d.* FROM documents_fts f
                JOIN documents d ON d.rowid = f.rowid
                WHERE documents_fts MATCH ?
                  AND d.source = ?
                  AND d.available_at_us <= ?
                ORDER BY CASE WHEN d.source != 'arxiv' THEN bm25(documents_fts) END,
                         CASE WHEN d.source = 'arxiv' THEN instr(lower(d.title || ' ' || d.abstract), lower(?)) = 0 END,
                         d.available_at_us DESC, d.version
                LIMIT ?
                """,
                (fts_expr, source, cutoff_us, str(query).split()[0], max(limit * 4, 100)),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE source = ? AND available_at_us <= ?
                ORDER BY available_at_us DESC
                LIMIT ?
                """,
                (source, cutoff_us, max(limit * 2, 50)),
            ).fetchall()

        docs = []
        for r in rows:
            doc = self._row_to_doc(r)
            if not research_visible(doc["available_at"], eff_cutoff):
                continue
            if source == "duckduckgo":
                if not _matches_web_query(doc, query):
                    continue
            elif source != "arxiv" or not fts_expr:
                historical_text = (doc["title"] + " " + doc["abstract"]).casefold()
                if not all(word in historical_text for word in query.casefold().split()):
                    continue
            docs.append(doc)
            if len(docs) >= limit:
                break
        return docs, "ok"

    def read_fulltext(self, doc_id: str, cutoff: datetime) -> tuple[str, str] | None:
        eff_cutoff, cutoff_us = self._effective_cutoff(cutoff)
        row = self._conn.execute(
            """
            SELECT d.available_at, f.fulltext_zlib, f.fulltext_sha256
            FROM documents d
            JOIN document_fulltext f ON f.doc_id = d.doc_id
            WHERE d.doc_id = ? AND d.available_at_us <= ?
            """,
            (doc_id, cutoff_us),
        ).fetchone()
        if row is None or not research_visible(row["available_at"], eff_cutoff):
            return None
        raw = zlib.decompress(row["fulltext_zlib"])
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["fulltext_sha256"]:
            raise DataConflict(f"corrupted fulltext blob for {doc_id}")
        return raw.decode("utf-8"), digest


class LocalMaterials:
    """Zero-network drop-in replacement for quant_bench.data.research_material.Materials."""

    def __init__(self, task, event, deadline, store: LocalResearchStore | dict[str, LocalResearchStore] | None):
        self.task = task
        self.event = event
        self.deadline = deadline
        self.stores = store if isinstance(store, dict) else dict.fromkeys(task.research_sources, store)
        self.documents: dict[str, tuple[dict, str, datetime, str]] = {}
        self.pages: dict[tuple, tuple[list[dict], dict[str, str]]] = {}
        self.fulltext: dict[str, tuple[str, str]] = {}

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
            sources = tuple(s for s in sources if s in RESEARCH_SOURCES["papers"])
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
            for s in sources:
                store = self.stores.get(s)
                if store is None:
                    rows, status[s] = [], "no_coverage"
                else:
                    rows, status[s] = store.search_source(s, query, cutoff)
                groups[s] = [r for r in rows if research_visible(r.get("available_at"), cutoff)]
            if source in {"duckduckgo", "akshare_news", "akshare_reports", "cninfo_announcements", "alternative_news_cctv"}:
                papers = sorted(
                    groups[source],
                    key=lambda p: (datetime.fromisoformat(p["available_at"]), p["url"]),
                    reverse=True,
                )
            else:
                papers, _ = rank(sorted(dedup(groups), key=lambda p: p["version"]), [query])
            entries = []
            for paper in papers:
                handle = uuid.uuid4().hex
                text = paper["abstract"]
                metadata = {
                    k: paper[k]
                    for k in ("title", "version", "available_at", "source", "authors", "evidence", "url", "truncated", "parser")
                    if k in paper
                }
                self.documents[handle] = (metadata, text, cutoff, paper["doc_id"])
                self.event(
                    "research_document",
                    result_id=handle,
                    source=paper["source"],
                    version=paper["version"],
                    cutoff=cutoff.isoformat(),
                    available_at=paper["available_at"],
                    sha256=fingerprint([metadata, text]),
                )
                entries.append(dict(metadata, result_id=handle, preview=text[:320]))
            self.pages[key] = (entries, status)
        entries, status = self.pages[key]
        self.event(
            "research_search",
            query_hash=fingerprint(query),
            cutoff=cutoff.isoformat(),
            sources=status,
            count=len(entries),
            offset=offset,
        )
        return {
            "results": entries[offset : offset + 5],
            "sources": status,
            "cutoff": cutoff.isoformat(),
            "next_offset": offset + 5 if offset + 5 < len(entries) else None,
        }

    def read(self, result_id, offset=0, part="text", as_of=None):
        if not isinstance(result_id, str) or result_id not in self.documents:
            raise CandidateError("unknown research result")
        if type(offset) is not int or offset < 0:
            raise CandidateError("invalid research offset")
        metadata, text, cutoff, doc_id = self.documents[result_id]
        cutoff = min(cutoff, research_as_of(self.task, as_of))
        if not research_visible(metadata.get("available_at"), cutoff):
            raise CandidateError("invalid research cutoff")
        if metadata["source"] == "cninfo_announcements" and part in {"text", "fulltext"}:
            if result_id not in self.fulltext:
                content = self.stores[metadata["source"]].read_fulltext(doc_id, cutoff)
                self.event(
                    "research_fulltext",
                    result_id=result_id,
                    version=metadata["version"],
                    status="ok" if content is not None else "unavailable",
                    sha256=content[1] if content is not None else None,
                )
                if content is None:
                    raise DataUnavailable("announcement PDF unavailable in frozen snapshot")
                self.fulltext[result_id] = content
            text, digest = self.fulltext[result_id]
            metadata = dict(metadata, pdf_sha256=digest)
        elif part == "fulltext" and metadata["source"] in {"arxiv", "semantic_scholar"}:
            if result_id not in self.fulltext:
                content = self.stores[metadata["source"]].read_fulltext(doc_id, cutoff)
                self.event(
                    "research_fulltext",
                    result_id=result_id,
                    version=metadata["version"],
                    status="ok" if content is not None else "unavailable",
                    sha256=fingerprint(content[0]) if content is not None else None,
                )
                if content is None:
                    raise DataUnavailable("versioned full text unavailable in frozen snapshot")
                self.fulltext[result_id] = content
            text = self.fulltext[result_id][0]
        elif part != "text":
            raise CandidateError("unavailable research part")
        end = offset + 4096
        return dict(
            metadata,
            result_id=result_id,
            text=text[offset:end],
            next_offset=end if end < len(text) else None,
        )
