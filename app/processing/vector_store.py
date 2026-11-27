"""Persistent FAISS vector store: one index per student and course.

Layout: <indexes_dir>/<user_id>/<course_id>/index.faiss + manifest.json

- Index type: IndexIDMap2(IndexFlatIP(dim)). Exact search, which is fast at course scale, and it supports
  removal by id. Vectors are normalised, so scores are cosine similarities.
- Writes take a per-index file lock, write to temporary files and atomically replace them: the index first,
  then the manifest. The manifest records the index file's SHA-256, so a crash between the two replaces is
  detected on load as a checksum mismatch.
- Loaded indexes are cached in-process and reloaded when the manifest on disk changes (another worker wrote).
- MongoDB's document_chunks collection is the source of truth. `IndexStatus` lets the caller compare the
  index with it and rebuild when they disagree.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any

import faiss
import numpy as np
from filelock import FileLock

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
INDEX_FILE = "index.faiss"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class IndexStatus:
    exists: bool
    healthy: bool           # files present, readable, checksum and dimension match
    count: int
    model: str | None
    reason: str = ""


@dataclass
class _Loaded:
    index: Any
    manifest_mtime_ns: int
    index_mtime_ns: int
    index_size: int


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class FaissVectorStore:
    def __init__(self, root: Path, *, dimension: int, model_name: str) -> None:
        self._root = Path(root)
        self._dim = dimension
        self._model = model_name
        self._cache: dict[tuple[str, str], _Loaded] = {}
        self._mutex = RLock()

    # -- paths -----------------------------------------------------------------------------------
    def _dir(self, user_id: str, course_id: str) -> Path:
        for part in (user_id, course_id):
            if not part.isalnum():  # ObjectId hex strings only: never a path from user input
                raise ValueError("invalid index key")
        return self._root / user_id / course_id

    def _lock(self, directory: Path) -> FileLock:
        directory.mkdir(parents=True, exist_ok=True)
        return FileLock(str(directory / ".lock"), timeout=60)

    def _cache_entry(self, directory: Path, index: Any) -> _Loaded:
        manifest_path = directory / MANIFEST_FILE
        index_path = directory / INDEX_FILE
        manifest_mtime_ns = manifest_path.stat().st_mtime_ns if manifest_path.exists() else -1
        if index_path.exists():
            index_stat = index_path.stat()
            index_mtime_ns = index_stat.st_mtime_ns
            index_size = index_stat.st_size
        else:
            index_mtime_ns = -1
            index_size = 0
        return _Loaded(
            index=index,
            manifest_mtime_ns=manifest_mtime_ns,
            index_mtime_ns=index_mtime_ns,
            index_size=index_size,
        )

    # -- status and loading ----------------------------------------------------------------------
    def status(self, user_id: str, course_id: str) -> IndexStatus:
        directory = self._dir(user_id, course_id)
        index_path, manifest_path = directory / INDEX_FILE, directory / MANIFEST_FILE
        if not index_path.exists() and not manifest_path.exists():
            return IndexStatus(exists=False, healthy=False, count=0, model=None, reason="missing")
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, ValueError):
            return IndexStatus(True, False, 0, None, "manifest unreadable")
        # Fast path: this exact manifest and index file were already verified when loaded or written
        # by this process, so recomputing the checksum on every status check is skipped.
        cached = self._cache.get((user_id, course_id))
        index_stat = index_path.stat() if index_path.exists() else None
        if (
            cached is not None
            and index_stat is not None
            and cached.manifest_mtime_ns == manifest_path.stat().st_mtime_ns
            and cached.index_mtime_ns == index_stat.st_mtime_ns
            and cached.index_size == index_stat.st_size
        ):
            return IndexStatus(True, True, int(cached.index.ntotal), manifest.get("model"))
        if not index_path.exists():
            return IndexStatus(True, False, 0, manifest.get("model"), "index file missing")
        if manifest.get("sha256") != _sha256(index_path):
            return IndexStatus(True, False, 0, manifest.get("model"), "checksum mismatch")
        if manifest.get("dimension") != self._dim:
            return IndexStatus(True, False, 0, manifest.get("model"), "dimension mismatch")
        return IndexStatus(True, True, int(manifest.get("count", 0)), manifest.get("model"))

    def _new_index(self) -> Any:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self._dim))

    def _load(self, user_id: str, course_id: str) -> Any:
        """Return the index from cache, or from disk if the manifest or index changed, or a new empty one."""
        key = (user_id, course_id)
        directory = self._dir(user_id, course_id)
        manifest_path = directory / MANIFEST_FILE
        index_path = directory / INDEX_FILE
        mtime = manifest_path.stat().st_mtime_ns if manifest_path.exists() else -1
        index_stat = index_path.stat() if index_path.exists() else None
        cached = self._cache.get(key)
        if (
            cached is not None
            and index_stat is not None
            and cached.manifest_mtime_ns == mtime
            and cached.index_mtime_ns == index_stat.st_mtime_ns
            and cached.index_size == index_stat.st_size
        ):
            return cached.index
        status = self.status(user_id, course_id)
        if not status.exists:
            index = self._new_index()
        elif not status.healthy:
            raise CorruptIndexError(status.reason)
        else:
            index = faiss.read_index(str(index_path))
        self._cache[key] = self._cache_entry(directory, index)
        return index

    def _save(self, user_id: str, course_id: str, index: Any) -> None:
        directory = self._dir(user_id, course_id)
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_index = tempfile.mkstemp(dir=directory, suffix=".faiss.tmp")
        os.close(fd)
        faiss.write_index(index, tmp_index)
        manifest = {"version": MANIFEST_VERSION, "dimension": self._dim, "model": self._model,
                    "count": int(index.ntotal), "sha256": _sha256(Path(tmp_index)),
                    "updated_at": datetime.now(UTC).isoformat()}
        fd, tmp_manifest = tempfile.mkstemp(dir=directory, suffix=".json.tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(manifest, fh)
        os.replace(tmp_index, directory / INDEX_FILE)
        os.replace(tmp_manifest, directory / MANIFEST_FILE)
        self._cache[(user_id, course_id)] = self._cache_entry(directory, index)

    # -- writes ----------------------------------------------------------------------------------
    def add(self, user_id: str, course_id: str, ids: list[int], vectors: np.ndarray) -> int:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors differ in length")
        if len(ids) == 0:
            return self.count(user_id, course_id)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape[1] != self._dim:
            raise ValueError(f"expected {self._dim}-dimensional vectors, got {vectors.shape[1]}")
        directory = self._dir(user_id, course_id)
        with self._mutex, self._lock(directory):
            index = self._load(user_id, course_id)
            id_array = np.asarray(ids, dtype=np.int64)
            # Idempotent: if a concurrent rebuild already inserted these ids, replace rather than duplicate them.
            index.remove_ids(id_array)
            index.add_with_ids(vectors, id_array)
            self._save(user_id, course_id, index)
            return int(index.ntotal)

    def remove(self, user_id: str, course_id: str, ids: list[int]) -> int:
        """Remove vectors by id; returns how many were removed."""
        if not ids:
            return 0
        directory = self._dir(user_id, course_id)
        with self._mutex, self._lock(directory):
            index = self._load(user_id, course_id)
            removed = int(index.remove_ids(np.asarray(ids, dtype=np.int64)))
            self._save(user_id, course_id, index)
            return removed

    def replace_all(self, user_id: str, course_id: str, ids: list[int], vectors: np.ndarray) -> int:
        """Rebuild the index from scratch (used for recovery)."""
        directory = self._dir(user_id, course_id)
        with self._mutex, self._lock(directory):
            index = self._new_index()
            if ids:
                index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), np.asarray(ids, dtype=np.int64))
            self._save(user_id, course_id, index)
            return int(index.ntotal)

    def delete_index(self, user_id: str, course_id: str) -> None:
        directory = self._dir(user_id, course_id)
        with self._mutex:
            self._cache.pop((user_id, course_id), None)
            shutil.rmtree(directory, ignore_errors=True)

    # -- reads -----------------------------------------------------------------------------------
    def count(self, user_id: str, course_id: str) -> int:
        with self._mutex:
            return int(self._load(user_id, course_id).ntotal)

    def reconstruct(self, user_id: str, course_id: str, vector_id: int) -> np.ndarray:
        """Read a stored vector back by id (used to re-tag topics without re-embedding)."""
        with self._mutex:
            return np.asarray(self._load(user_id, course_id).reconstruct(int(vector_id)), dtype=np.float32)

    def search(self, user_id: str, course_id: str, query: np.ndarray, k: int, *,
               allowed_ids: list[int] | None = None) -> list[tuple[int, float]]:
        """Top-k (vector_id, cosine score), best first. `allowed_ids` restricts the search to those ids."""
        with self._mutex:
            index = self._load(user_id, course_id)
            if index.ntotal == 0 or k <= 0 or (allowed_ids is not None and not allowed_ids):
                return []
            q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
            k = min(k, int(index.ntotal))
            if allowed_ids is not None:
                params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.asarray(allowed_ids, dtype=np.int64)))
                scores, ids = index.search(q, k, params=params)
            else:
                scores, ids = index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]


class CorruptIndexError(RuntimeError):
    """The index on disk cannot be trusted and must be rebuilt from MongoDB."""