"""Semantic retrieval with source attribution, relevance threshold, MMR diversification and a token budget."""

from __future__ import annotations

import numpy as np

from app.config.settings import Settings
from app.core.errors import InvalidInputError
from app.processing.embeddings import Embedder
from app.processing.mmr import mmr_select
from app.processing.vector_store import CorruptIndexError, FaissVectorStore
from app.repositories.courses import CourseRepository
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.schemas.documents import RetrievalResult, RetrievedPassage
from app.services.index_service import IndexService

MAX_QUERY_CHARS = 2000


class RetrievalService:
    def __init__(self, *, courses: CourseRepository, documents: DocumentRepository, chunks: ChunkRepository,
                 embedder: Embedder, store: FaissVectorStore, index: IndexService, settings: Settings) -> None:
        self._courses = courses
        self._documents = documents
        self._chunks = chunks
        self._embedder = embedder
        self._store = store
        self._index = index
        self._settings = settings

    def search(self, user_id: str, course_id: str, query: str, *, top_k: int | None = None,
               min_score: float | None = None, document_ids: list[str] | None = None, diversify: bool = True,
               max_context_tokens: int | None = None) -> RetrievalResult:
        """Search a course's passages.

        Steps: vector search over `retrieval_candidates` → drop hits below the relevance threshold →
        MMR to `top_k` (or plain top-k when `diversify` is False) → stop adding passages once the
        context token budget is reached. Passages get source ids S1, S2, ... in final order.
        """
        query = query.strip()
        if not query:
            raise InvalidInputError("empty query", user_message="Please enter a question.")
        if len(query) > MAX_QUERY_CHARS:
            raise InvalidInputError("query too long", user_message=f"Please keep questions under {MAX_QUERY_CHARS} "
                                                                   "characters.")
        # Ownership is checked against the session's user, so another student's course can't be searched.
        self._courses.get(user_id, course_id)
        rebuilt = self._index.ensure_consistent(user_id, course_id) == "rebuilt"
        top_k = top_k or self._settings.retrieval_top_k
        threshold = self._settings.retrieval_min_score if min_score is None else min_score

        allowed = None
        if document_ids:
            allowed = self._chunks.vector_ids_for_documents(user_id, course_id, document_ids)
        vector = self._embedder.embed_query(query)
        try:
            hits = self._store.search(user_id, course_id, vector, self._settings.retrieval_candidates,
                                      allowed_ids=allowed)
        except CorruptIndexError:
            self._index.rebuild(user_id, course_id)
            rebuilt = True
            hits = self._store.search(user_id, course_id, vector, self._settings.retrieval_candidates,
                                      allowed_ids=allowed)

        relevant = [(vid, score) for vid, score in hits if score >= threshold]
        scores = dict(relevant)
        chunks = self._chunks.get_by_vector_ids(user_id, course_id, [vid for vid, _ in relevant])
        names = self._documents.get_many(user_id, list({c.document_id for c in chunks}))
        chunks = [c for c in chunks if str(c.document_id) in names]  # drop hits of just-deleted documents

        if diversify and len(chunks) > 1:
            vectors = np.vstack([self._store.reconstruct(user_id, course_id, c.vector_id) for c in chunks])
            order = mmr_select([scores[c.vector_id] for c in chunks], vectors, top_k,
                               self._settings.retrieval_mmr_lambda)
            chunks = [chunks[i] for i in order]
        else:
            chunks = chunks[:top_k]

        budget = self._settings.context_max_tokens if max_context_tokens is None else max_context_tokens
        selected, used = [], 0
        for chunk in chunks:
            if selected and used + chunk.token_count > budget:
                break  # always keep at least the best passage
            selected.append(chunk)
            used += chunk.token_count

        passages = []
        for chunk in selected:
            document = names[str(chunk.document_id)]
            passages.append(RetrievedPassage(
                source_id=f"S{len(passages) + 1}", chunk_id=str(chunk.id), document_id=str(chunk.document_id),
                document_name=document.original_filename, page_start=chunk.page_start, page_end=chunk.page_end,
                score=round(scores[chunk.vector_id], 4), text=chunk.text, topic_ids=chunk.topic_ids,
                injection_flags=chunk.injection_flags))
        return RetrievalResult(query=query, passages=passages, candidates_considered=len(hits),
                               index_rebuilt=rebuilt)