"""Keeps each course's FAISS index consistent with MongoDB, which is the source of truth.

`ensure_consistent` runs before every index read and write. It rebuilds the index from document_chunks
(re-embedding the stored text) when the index is missing, corrupt, built with another embedding model,
or holds a different number of vectors than MongoDB has chunks. That covers restarts on a fresh volume,
crashes between the MongoDB write and the FAISS write, and embedding-model upgrades.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

from app.core.clock import Clock
from app.processing.embeddings import Embedder
from app.processing.vector_store import FaissVectorStore
from app.repositories.courses import CourseRepository
from app.repositories.documents import ChunkRepository

logger = logging.getLogger(__name__)

REBUILD_BATCH = 256


class IndexService:
    def __init__(self, chunks: ChunkRepository, courses: CourseRepository, embedder: Embedder,
                 store: FaissVectorStore, clock: Clock) -> None:
        self._chunks = chunks
        self._courses = courses
        self._embedder = embedder
        self._store = store
        self._clock = clock

    def ensure_consistent(self, user_id: str, course_id: str) -> Literal["ok", "rebuilt"]:
        status = self._store.status(user_id, course_id)
        expected = self._chunks.count_for_course(user_id, course_id)
        if status.healthy and status.count == expected and (expected == 0 or status.model == self._embedder.model_name):
            return "ok"
        if not status.exists and expected == 0:
            return "ok"
        reason = status.reason or (f"count {status.count} != {expected}" if status.count != expected
                                   else f"model {status.model} != {self._embedder.model_name}")
        logger.warning("rebuilding vector index", extra={"user_id": user_id, "course_id": course_id,
                                                         "reason": reason})
        self.rebuild(user_id, course_id)
        return "rebuilt"

    def rebuild(self, user_id: str, course_id: str) -> int:
        ids: list[int] = []
        batches: list[np.ndarray] = []
        texts: list[str] = []
        for chunk in self._chunks.iter_for_course(user_id, course_id):
            ids.append(chunk.vector_id)
            texts.append(chunk.text)
            if len(texts) >= REBUILD_BATCH:
                batches.append(self._embedder.embed_documents(texts))
                texts = []
        if texts:
            batches.append(self._embedder.embed_documents(texts))
        vectors = np.vstack(batches) if batches else np.zeros((0, self._embedder.dimension), dtype=np.float32)
        count = self._store.replace_all(user_id, course_id, ids, vectors)
        self._courses.update_vector_index_info(user_id, course_id, chunk_count=count,
                                               embedding_model=self._embedder.model_name,
                                               built_at=self._clock.now())
        return count