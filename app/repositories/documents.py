from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Any

from pymongo import ReturnDocument

from app.core.errors import ConflictError, NotFoundError
from app.models.document import ChunkingInfo, Document, DocumentChunk, DocumentStatus
from app.repositories.base import Repository


class DocumentRepository(Repository[Document]):
    model = Document

    def create(self, document: Document) -> Document:
        return self._insert(document, on_duplicate=lambda: ConflictError(
            "duplicate document", user_message="This file has already been uploaded to this course."))

    def get(self, user_id: Any, document_id: Any) -> Document:
        doc = self._load(self._col.find_one(
            self._scoped(user_id, {"_id": self._oid(document_id, "document"), "is_deleted": False})))
        if doc is None:
            raise NotFoundError("document not found")
        return doc

    def list_for_course(self, user_id: Any, course_id: Any) -> list[Document]:
        return list(self._iter(
            self._scoped(user_id, {"course_id": self._oid(course_id, "course"), "is_deleted": False}),
            sort=[("created_at", -1)]))

    def find_by_hash(self, user_id: Any, course_id: Any, content_sha256: str) -> Document | None:
        return self._load(self._col.find_one(self._scoped(user_id, {
            "course_id": self._oid(course_id, "course"), "content_sha256": content_sha256,
            "is_deleted": False})))

    def count_for_user(self, user_id: Any, *, status: DocumentStatus | None = None) -> int:
        extra: dict[str, Any] = {"is_deleted": False}
        if status:
            extra["status"] = status
        return self._col.count_documents(self._scoped(user_id, extra))

    def update_status(self, user_id: Any, document_id: Any, status: DocumentStatus, at: datetime, *,
                      error: str | None = None, page_count: int | None = None,
                      chunk_count: int | None = None, topic_ids: list[str] | None = None,
                      embedding_model: str | None = None, chunking: ChunkingInfo | None = None) -> Document:
        fields: dict[str, Any] = {"status": status, "error": error, "updated_at": at}
        if status == "indexed":
            fields["indexed_at"] = at
        for key, value in (("page_count", page_count), ("chunk_count", chunk_count),
                           ("topic_ids", topic_ids), ("embedding_model", embedding_model)):
            if value is not None:
                fields[key] = value
        if chunking is not None:
            fields["chunking"] = chunking.model_dump(mode="python")
        doc = self._col.find_one_and_update(
            self._scoped(user_id, {"_id": self._oid(document_id, "document"), "is_deleted": False}),
            {"$set": fields}, return_document=ReturnDocument.AFTER)
        if doc is None:
            raise NotFoundError("document not found")
        return Document.from_document(doc)

    def soft_delete(self, user_id: Any, document_id: Any, at: datetime) -> None:
        result = self._col.update_one(
            self._scoped(user_id, {"_id": self._oid(document_id, "document"), "is_deleted": False}),
            {"$set": {"is_deleted": True, "status": "deleted", "updated_at": at}})
        if result.matched_count == 0:
            raise NotFoundError("document not found")

    def get_many(self, user_id: Any, document_ids: list[Any]) -> dict[str, Document]:
        ids = [self._oid(d, "document") for d in document_ids]
        return {str(d.id): d for d in self._iter(self._scoped(user_id, {"_id": {"$in": ids}}))}

    def set_topic_ids(self, user_id: Any, document_id: Any, topic_ids: list[str], at: datetime) -> None:
        self._col.update_one(self._scoped(user_id, {"_id": self._oid(document_id, "document")}),
                             {"$set": {"topic_ids": topic_ids, "updated_at": at}})


class ChunkRepository(Repository[DocumentChunk]):
    model = DocumentChunk

    def insert_many(self, chunks: list[DocumentChunk]) -> None:
        if chunks:
            self._col.insert_many([c.to_document() for c in chunks], ordered=True)

    def get_by_vector_ids(self, user_id: Any, course_id: Any, vector_ids: list[int]) -> list[DocumentChunk]:
        """Map FAISS hits back to chunks, preserving the order of `vector_ids` (best hit first)."""
        if not vector_ids:
            return []
        found = {c.vector_id: c for c in self._iter(self._scoped(user_id, {
            "course_id": self._oid(course_id, "course"), "vector_id": {"$in": list(vector_ids)}}))}
        return [found[v] for v in vector_ids if v in found]

    def get_many(self, user_id: Any, chunk_ids: list[Any]) -> dict[str, DocumentChunk]:
        """Chunks by id, keyed by the id as a string. Ids that don't exist (or aren't this student's) are absent."""
        if not chunk_ids:
            return {}
        query = self._scoped(user_id, {"_id": {"$in": [self._oid(c, "chunk") for c in chunk_ids]}})
        return {str(c.id): c for c in self._iter(query)}

    def list_for_document(self, user_id: Any, document_id: Any) -> list[DocumentChunk]:
        return list(self._iter(self._scoped(user_id, {"document_id": self._oid(document_id, "document")}),
                               sort=[("chunk_index", 1)]))

    def iter_for_course(self, user_id: Any, course_id: Any) -> Iterator[DocumentChunk]:
        return self._iter(self._scoped(user_id, {"course_id": self._oid(course_id, "course")}),
                          sort=[("vector_id", 1)])

    def count_for_course(self, user_id: Any, course_id: Any) -> int:
        return self._col.count_documents(self._scoped(user_id, {"course_id": self._oid(course_id, "course")}))

    def vector_ids_for_documents(self, user_id: Any, course_id: Any, document_ids: list[Any]) -> list[int]:
        query = self._scoped(user_id, {"course_id": self._oid(course_id, "course"),
                                       "document_id": {"$in": [self._oid(d, "document") for d in document_ids]}})
        return [d["vector_id"] for d in self._col.find(query, {"vector_id": 1})]

    def set_topic_ids(self, user_id: Any, updates: dict[Any, list[str]]) -> None:
        """Set topic_ids for many chunks: {chunk_id: [topic ids]}.

        Chunks with the same topic list are updated together with one update_many, so a course needs
        only as many writes as it has distinct topic combinations.
        """
        groups: dict[tuple[str, ...], list[Any]] = {}
        for chunk_id, topics in updates.items():
            groups.setdefault(tuple(topics), []).append(self._oid(chunk_id, "chunk"))
        for topics, ids in groups.items():
            self._col.update_many(self._scoped(user_id, {"_id": {"$in": ids}}),
                                  {"$set": {"topic_ids": list(topics)}})

    def delete_for_course(self, user_id: Any, course_id: Any) -> int:
        return self._col.delete_many(self._scoped(user_id, {"course_id": self._oid(course_id, "course")})).deleted_count

    def delete_for_document(self, user_id: Any, document_id: Any) -> list[int]:
        """Delete a document's chunks and return their vector ids so the caller can remove them from FAISS."""
        query = self._scoped(user_id, {"document_id": self._oid(document_id, "document")})
        vector_ids = [d["vector_id"] for d in self._col.find(query, {"vector_id": 1})]
        self._col.delete_many(query)
        return vector_ids