"""Versioned offline frozen snapshot store, point-in-time corpus, and verification utilities."""
from .corpus import CorpusWriter, LocalMaterials, LocalResearchStore
from .schema import FileEntry, SnapshotCoverage, SnapshotManifest, TABLE_SCHEMAS
from .store import LocalSnapshotSkill, LocalSnapshotStore
from .verify import materialize_cutoff_view, verify_snapshot

__all__ = [
    "CorpusWriter",
    "FileEntry",
    "LocalMaterials",
    "LocalResearchStore",
    "LocalSnapshotSkill",
    "LocalSnapshotStore",
    "SnapshotCoverage",
    "SnapshotManifest",
    "TABLE_SCHEMAS",
    "materialize_cutoff_view",
    "verify_snapshot",
]
