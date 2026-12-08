"""Persistent caches for research documents, search results and point-in-time market requests."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_search_key(source: str, query: Any, cutoff_iso: str) -> str:
    payload = json.dumps([source, query, cutoff_iso], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(payload)


def canonical_market_key(kind: str, market: str, symbol: str, params: dict[str, Any]) -> str:
    payload = json.dumps([kind, market, symbol, params], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_text(payload)


def canonical_doc_key(source: str, doc: dict) -> str:
    """Global immutable content key so different queries share cached documents/fulltexts."""
    version = str(doc.get("version") or "").strip()
    if source == "arxiv" and version:
        return f"arxiv:{version}"
    if source == "openreview" and version:
        return f"openreview:{version}"
    if source == "github" and version:
        title = str(doc.get("title") or "").strip()
        return f"github:{title}@{version}"
    url = str(doc.get("url") or "").strip()
    if url:
        return f"{source}:url:{_sha256_text(url)}"
    if version:
        return f"{source}:ver:{_sha256_text(version)}"
    title = str(doc.get("title") or "")
    available = str(doc.get("available_at") or "")
    return f"{source}:anon:{_sha256_text(title + '|' + available)}"


class GatewayCache:
    """Thread-safe SQLite WAL persistent cache for audited research & market results."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS search_cache (
        cache_key   TEXT PRIMARY KEY,
        source      TEXT NOT NULL,
        query_json  TEXT NOT NULL,
        cutoff_iso  TEXT NOT NULL,
        status      TEXT NOT NULL,
        docs_json   TEXT NOT NULL,
        created_at  TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_search_source_cutoff ON search_cache(source, cutoff_iso);

    CREATE TABLE IF NOT EXISTS document_cache (
        doc_key      TEXT NOT NULL,
        part         TEXT NOT NULL,
        source       TEXT NOT NULL,
        version      TEXT NOT NULL,
        available_at TEXT NOT NULL,
        text         TEXT NOT NULL,
        sha256       TEXT NOT NULL,
        meta_json    TEXT NOT NULL,
        created_at   TEXT NOT NULL,
        PRIMARY KEY (doc_key, part)
    );
    CREATE INDEX IF NOT EXISTS idx_doc_source ON document_cache(source);

    CREATE TABLE IF NOT EXISTS market_cache (
        cache_key   TEXT PRIMARY KEY,
        kind        TEXT NOT NULL,
        market      TEXT NOT NULL,
        symbol      TEXT NOT NULL,
        params_json TEXT NOT NULL,
        cutoff_date TEXT NOT NULL,
        status      TEXT NOT NULL,
        rows_json   TEXT NOT NULL,
        created_at  TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_market_lookup ON market_cache(kind, market, symbol);
    """

    def __init__(self, sqlite_path: str | Path):
        self.path = Path(sqlite_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(self.SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_search(self, source: str, query: Any, cutoff_iso: str) -> tuple[list[dict], str] | None:
        key = canonical_search_key(source, query, cutoff_iso)
        with self._lock:
            row = self._conn.execute(
                "SELECT docs_json, status FROM search_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["docs_json"]), str(row["status"])

    def put_search(self, source: str, query: Any, cutoff_iso: str, docs: list[dict], status: str) -> None:
        if status not in ("ok", "partial"):
            return
        key = canonical_search_key(source, query, cutoff_iso)
        now = datetime.now(timezone.utc).isoformat()
        query_json = json.dumps(query, ensure_ascii=False, sort_keys=True)
        docs_json = json.dumps(docs, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO search_cache
                   (cache_key, source, query_json, cutoff_iso, status, docs_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (key, source, query_json, cutoff_iso, status, docs_json, now),
            )
            self._conn.commit()

    def get_document(self, doc_key: str, part: str = "fulltext") -> dict | None:
        with self._lock:
            row = self._conn.execute(
                """SELECT doc_key, part, source, version, available_at, text, sha256, meta_json
                   FROM document_cache WHERE doc_key = ? AND part = ?""",
                (doc_key, part),
            ).fetchone()
        if row is None:
            return None
        return {
            "doc_key": row["doc_key"],
            "part": row["part"],
            "source": row["source"],
            "version": row["version"],
            "available_at": row["available_at"],
            "text": row["text"],
            "sha256": row["sha256"],
            "meta": json.loads(row["meta_json"]),
        }

    def put_document(
        self,
        *,
        doc_key: str,
        source: str,
        version: str,
        available_at: str,
        part: str,
        text: str,
        sha256: str,
        meta: dict | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO document_cache
                   (doc_key, part, source, version, available_at, text, sha256, meta_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc_key,
                    part,
                    source,
                    version,
                    available_at,
                    text,
                    sha256,
                    json.dumps(meta or {}, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()

    def get_market(self, kind: str, market: str, symbol: str, params: dict[str, Any]) -> tuple[list[dict], str] | None:
        key = canonical_market_key(kind, market, symbol, params)
        with self._lock:
            row = self._conn.execute(
                "SELECT rows_json, status FROM market_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["rows_json"]), str(row["status"])

    def put_market(
        self,
        *,
        kind: str,
        market: str,
        symbol: str,
        params: dict[str, Any],
        cutoff_date: str,
        rows: list[dict],
        status: str,
    ) -> None:
        if status not in ("ok", "partial"):
            return
        key = canonical_market_key(kind, market, symbol, params)
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps(rows, ensure_ascii=False, sort_keys=True)
        from quant_bench.contracts import DataConflict
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            previous = self._conn.execute(
                "SELECT rows_json, status FROM market_cache WHERE cache_key=?", (key,)
            ).fetchone()
            if previous is not None and previous["status"] == "ok":
                if status == "ok" and json.loads(previous["rows_json"]) != rows:
                    raise DataConflict(f"market source changed its frozen response for {market}/{symbol}")
                return
            self._conn.execute(
                """INSERT OR REPLACE INTO market_cache
                   (cache_key, kind, market, symbol, params_json, cutoff_date, status, rows_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (key, kind, market, symbol, json.dumps(params, ensure_ascii=False, sort_keys=True),
                 cutoff_date, status, payload, now),
            )

    def stats(self) -> dict[str, int]:
        with self._lock:
            s_cnt = self._conn.execute("SELECT COUNT(*) FROM search_cache").fetchone()[0]
            d_cnt = self._conn.execute("SELECT COUNT(*) FROM document_cache").fetchone()[0]
            m_cnt = self._conn.execute("SELECT COUNT(*) FROM market_cache").fetchone()[0]
        return {"search_entries": int(s_cnt), "document_entries": int(d_cnt), "market_entries": int(m_cnt)}
