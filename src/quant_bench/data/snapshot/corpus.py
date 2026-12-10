"""Frozen point-in-time research corpus backed by read-only SQLite + FTS5 + compressed fulltext."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import zlib
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote, urlsplit

from quant_bench.contracts import CandidateError, DataConflict, DataUnavailable
from quant_bench.data.session import SHANGHAI, research_visible
from quant_bench.data.snapshot.schema import dt_to_utc_us, iso_to_utc_us, tokenize_bilingual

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

STOCK_NEWS_SOURCES = ("akshare_news", "akshare_reports")


class StockNewsQuery(NamedTuple):
    symbol: str | None
    keywords: str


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

CREATE TABLE IF NOT EXISTS document_symbols (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    symbol TEXT NOT NULL,
    PRIMARY KEY (doc_id, symbol)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_document_symbols_stock ON document_symbols(symbol, doc_id);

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
        migrate_symbols = not self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='document_symbols'"
        ).fetchone()
        self.conn.executescript(CORPUS_DDL)
        if migrate_symbols:
            self.conn.execute(
                "INSERT INTO document_symbols SELECT doc_id, lower(symbol) FROM documents "
                "WHERE source IN (?, ?) AND NULLIF(symbol, '') IS NOT NULL", STOCK_NEWS_SOURCES)
            self.conn.execute("UPDATE documents SET symbol=NULL WHERE source IN (?, ?)", STOCK_NEWS_SOURCES)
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

    def copy_sources(self, source_db: Path, sources: tuple[str, ...], *, bounds=None, symbols=None) -> None:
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
            has_links = self.conn.execute(
                "SELECT 1 FROM previous.sqlite_master WHERE name='document_symbols'"
            ).fetchone()
            links = ("SELECT doc_id, symbol FROM previous.document_symbols" if has_links else
                     "SELECT doc_id, lower(symbol) AS symbol FROM previous.documents "
                     "WHERE source IN ('akshare_news','akshare_reports') AND NULLIF(symbol,'') IS NOT NULL")
            self.conn.execute(f"CREATE TEMP VIEW previous_links AS {links}")
            params = ", ".join("?" for _ in sources)
            where = f"source IN ({params})"
            values = list(sources)
            if bounds is not None:
                where += " AND available_at_us BETWEEN ? AND ?"
                values.extend(bounds)
            link_filter = ""
            if symbols is not None:
                self.conn.execute("CREATE TEMP TABLE IF NOT EXISTS scope(symbol TEXT PRIMARY KEY)")
                self.conn.execute("DELETE FROM scope")
                self.conn.executemany("INSERT OR IGNORE INTO scope VALUES (?)", ((s.lower(),) for s in symbols))
                link_filter = " WHERE l.symbol IN (SELECT symbol FROM scope)"
                where += """ AND CASE WHEN source IN ('akshare_news','akshare_reports') THEN
                    NOT EXISTS (SELECT 1 FROM previous_links l WHERE l.doc_id=d.doc_id) OR
                    EXISTS (SELECT 1 FROM previous_links l JOIN scope USING(symbol) WHERE l.doc_id=d.doc_id)
                    ELSE NULLIF(d.symbol,'') IS NULL OR lower(d.symbol) IN (SELECT symbol FROM scope) END"""
            select_columns = [
                "CASE WHEN source IN ('akshare_news','akshare_reports') THEN NULL ELSE symbol END"
                if col == "symbol" else col for col in columns.split(", ")
            ]
            with self.conn:
                self.conn.execute(
                    f"INSERT INTO main.documents ({columns}) SELECT {', '.join(select_columns)} "
                    f"FROM previous.documents d WHERE {where} ORDER BY rowid", values)
                self.conn.execute(
                    "INSERT OR IGNORE INTO main.document_symbols SELECT l.doc_id, l.symbol FROM previous_links l "
                    "JOIN main.documents d ON d.doc_id=l.doc_id" + link_filter)
                self.conn.execute(
                    "INSERT INTO main.document_fulltext SELECT f.* FROM previous.document_fulltext f "
                    "JOIN main.documents d ON d.doc_id = f.doc_id"
                )
        finally:
            self.conn.execute("DROP VIEW IF EXISTS temp.previous_links")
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
                symbol.lower() if symbol and source not in STOCK_NEWS_SOURCES else None,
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
        if symbol and source in STOCK_NEWS_SOURCES:
            self.conn.execute("INSERT OR IGNORE INTO document_symbols VALUES (?, ?)", (doc_id, symbol.lower()))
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
        self._has_links = bool(self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='document_symbols'").fetchone())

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

    def search_stock_news(self, source, query: StockNewsQuery, cutoff, universe=None, *, limit=50):
        _, cutoff_us = self._effective_cutoff(cutoff)
        conditions = ["d.source = ?", "d.available_at_us <= ?"]
        args = [source, cutoff_us]
        scope = [query.symbol] if query.symbol else universe
        if scope is not None:
            allowed = "SELECT value FROM json_each(?)"
            conditions.append(
                f"d.doc_id IN (SELECT doc_id FROM document_symbols WHERE symbol IN ({allowed}))"
                if self._has_links else f"lower(d.symbol) IN ({allowed})")
            args.append(json.dumps([s.lower() for s in scope]))
        tables = "documents d"
        order = "d.available_at_us DESC, d.doc_id"
        if query.keywords:
            expr = _build_fts_query(query.keywords)
            if not expr:
                return [], "ok"
            tables += " JOIN documents_fts ON documents_fts.rowid=d.rowid"
            conditions.append("documents_fts MATCH ?")
            args.append(expr)
            # Rank using this document only: corpus-wide IDF includes articles after the cutoff.
            words = list(dict.fromkeys(query.keywords.lower().split()))[:24]
            title_hits = " + ".join("(instr(lower(d.title), ?) > 0)" for _ in words)
            order = f"({title_hits}) DESC, " + order
            args.extend(words)
        sql = f"SELECT d.* FROM {tables} WHERE {' AND '.join(conditions)} ORDER BY {order} LIMIT ?"
        rows = self._conn.execute(sql, [*args, limit])
        return [self._row_to_doc(row) for row in rows], "ok"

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

        if source in STOCK_NEWS_SOURCES:
            symbol, _, keywords = query.partition(" ")
            return self.search_stock_news(source, StockNewsQuery(symbol, keywords), cutoff, limit=limit)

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
