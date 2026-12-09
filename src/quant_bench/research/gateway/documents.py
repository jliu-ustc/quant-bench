"""Stage 4: Zero-trust Egress PIT Verifier and structured JSONL Audit Logger."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from quant_bench.data.session import research_visible
from quant_bench.research.gateway.cache import canonical_doc_key


ARXIV_V1_RE = re.compile(r"^(?:[a-z-]+(?:\.[A-Za-z-]+)?/\d{7}|\d{4}\.\d{4,5})v1$", re.ASCII)
OPENREVIEW_VER_RE = re.compile(r"^https://openreview\.net/forum\?id=[A-Za-z0-9_-]+@\d+$", re.ASCII)
SHA40_RE = re.compile(r"^[0-9a-f]{40}$", re.ASCII)

# Explicit metadata allowlist: strips any future-leaking upstream fields (stars, forks, updated_at, ai_overview, etc.).
ALLOWED_METADATA_KEYS: tuple[str, ...] = (
    "title",
    "version",
    "available_at",
    "source",
    "authors",
    "evidence",
    "url",
    "truncated",
    "entry_kind",
    "doc_id",
    "parser",
)


def content_sha256(metadata: dict, text: str) -> str:
    payload = json.dumps([metadata, text], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditLogger:
    """Thread-safe audit trail writer supporting both callback and JSONL persistence."""

    def __init__(self, *, callback: Callable[..., Any] | None = None, jsonl_path: str | Path | None = None):
        self.callback = callback
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._lock = threading.RLock()
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        if self.callback is not None:
            self.callback(event, **fields)
        if self.jsonl_path is not None:
            record = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
            line = json.dumps(record, ensure_ascii=False, default=str)
            with self._lock:
                with self.jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")


class EgressVerifier:
    """Stage-4 zero-trust verifier: enforces PIT visibility, version proof, and strips future metadata."""

    def __init__(self, audit: AuditLogger):
        self.audit = audit

    def verify_document(self, raw_doc: Any, *, expected_source: str, cutoff: datetime) -> dict | None:
        if not isinstance(raw_doc, dict):
            self._drop(expected_source, cutoff, "invalid_record_type", raw_doc)
            return None

        source = str(raw_doc.get("source") or expected_source)
        if source != expected_source:
            self._drop(expected_source, cutoff, "source_mismatch", raw_doc)
            return None

        title = raw_doc.get("title")
        text = raw_doc.get("abstract")
        if text is None:
            text = raw_doc.get("text")
        if not isinstance(title, str) or not title.strip() or not isinstance(text, str):
            self._drop(source, cutoff, "missing_title_or_text", raw_doc)
            return None

        available_at = raw_doc.get("available_at")
        if not isinstance(available_at, str) or not research_visible(available_at, cutoff):
            self._drop(source, cutoff, "pit_future_or_missing_timestamp", raw_doc)
            return None

        version = str(raw_doc.get("version") or "").strip()
        if source == "arxiv":
            if not ARXIV_V1_RE.fullmatch(version):
                self._drop(source, cutoff, "pit_non_v1_arxiv", raw_doc)
                return None
        elif source == "openreview":
            if not OPENREVIEW_VER_RE.fullmatch(version):
                self._drop(source, cutoff, "pit_invalid_openreview_version", raw_doc)
                return None
        elif source == "github":
            evidence = str(raw_doc.get("evidence") or "").strip()
            if not SHA40_RE.fullmatch(version) or not SHA40_RE.fullmatch(evidence):
                self._drop(source, cutoff, "pit_unpinned_github_revision", raw_doc)
                return None
        else:
            if not version and not raw_doc.get("url"):
                self._drop(source, cutoff, "missing_provenance", raw_doc)
                return None

        sanitized = {k: raw_doc[k] for k in ALLOWED_METADATA_KEYS if k in raw_doc and raw_doc[k] is not None}
        sanitized["source"] = source
        sanitized["title"] = title.strip()
        sanitized["available_at"] = available_at
        if version:
            sanitized["version"] = version

        doc_key = canonical_doc_key(source, sanitized)
        digest = content_sha256(sanitized, text)
        return {
            "metadata": sanitized,
            "text": text,
            "doc_key": doc_key,
            "sha256": digest,
        }

    def verify_batch(self, raw_docs: list[dict], *, expected_source: str, cutoff: datetime) -> list[dict]:
        verified: list[dict] = []
        for item in raw_docs:
            checked = self.verify_document(item, expected_source=expected_source, cutoff=cutoff)
            if checked is not None:
                verified.append(checked)
        return verified

    def _drop(self, source: str, cutoff: datetime, reason: str, raw_doc: Any) -> None:
        title = raw_doc.get("title") if isinstance(raw_doc, dict) else None
        available_at = raw_doc.get("available_at") if isinstance(raw_doc, dict) else None
        version = raw_doc.get("version") if isinstance(raw_doc, dict) else None
        self.audit.emit(
            "audit_drop_pit_leak",
            source=source,
            cutoff=cutoff.isoformat(),
            reason=reason,
            title=str(title)[:120] if title is not None else None,
            version=str(version)[:120] if version is not None else None,
            available_at=available_at,
        )
