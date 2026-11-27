"""Document ingestion: validate → deduplicate → store → extract → clean → chunk → tag → embed → index.

Write order for one document: chunk records go to MongoDB first, vectors to FAISS second. If the process
dies in between, IndexService sees the count mismatch on the next access and rebuilds. A failure part-way
through ingestion removes the document's chunks and vectors again and marks the document `failed`, with
a message the student can understand.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from app.config.settings import Settings
from app.core.clock import Clock
from app.core.errors import AppError, NotFoundError
from app.models.document import ChunkingInfo, Document, DocumentChunk
from app.processing.chunker import CHUNKER_VERSION, chunk_pages
from app.processing.cleaner import clean_pages
from app.processing.embeddings import Embedder
from app.processing.file_store import FileStore
from app.processing.pdf_extractor import classify_extraction, extract_pdf
from app.processing.topic_tagger import TopicTagger
from app.processing.vector_store import FaissVectorStore
from app.repositories.courses import CourseRepository
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.schemas.documents import UploadResult
from app.security.injection import scan_for_injection
from app.security.uploads import validate_pdf
from app.services.index_service import IndexService

logger = logging.getLogger(__name__)

Progress = Callable[[float, str], None]
EMBED_BATCH = 64


def _no_progress(_: float, __: str) -> None:
    return None


class DocumentService:
    def __init__(self, *, documents: DocumentRepository, chunks: ChunkRepository, courses: CourseRepository,
                 files: FileStore, embedder: Embedder, store: FaissVectorStore, index: IndexService,
                 settings: Settings, clock: Clock) -> None:
        self._documents = documents
        self._chunks = chunks
        self._courses = courses
        self._files = files
        self._embedder = embedder
        self._store = store
        self._index = index
        self._settings = settings
        self._clock = clock

    # -- queries ---------------------------------------------------------------------------------
    def list(self, user_id: str, course_id: str) -> list[Document]:
        self._courses.get(user_id, course_id)  # ownership check
        return self._documents.list_for_course(user_id, course_id)

    def get(self, user_id: str, document_id: str) -> Document:
        return self._documents.get(user_id, document_id)

    # -- upload ----------------------------------------------------------------------------------
    def upload(self, user_id: str, course_id: str, filename: str, data: bytes,
               progress: Progress = _no_progress) -> UploadResult:
        course = self._courses.get(user_id, course_id)
        progress(0.02, "Checking the file")
        pdf = validate_pdf(filename, data, max_mb=self._settings.upload_max_mb,
                           max_pages=self._settings.upload_max_pages)
        existing = self._documents.find_by_hash(user_id, course_id, pdf.sha256)
        if existing is not None:
            progress(1.0, "Already uploaded")
            return UploadResult(document=existing, created=False,
                                message=f"“{pdf.display_name}” is already in this course as "
                                        f"“{existing.original_filename}”.")
        now = self._clock.now()
        document = Document(user_id=course.user_id, course_id=course.id, original_filename=pdf.display_name,
                            storage_key="pending", content_sha256=pdf.sha256, size_bytes=len(data),
                            page_count=pdf.page_count, created_at=now, updated_at=now)
        document.storage_key = FileStore.key_for(str(document.user_id), str(document.course_id), str(document.id))
        progress(0.06, "Saving the file")
        self._files.save(document.storage_key, data)
        try:
            self._documents.create(document)
        except AppError:
            self._files.delete(document.storage_key)
            raced = self._documents.find_by_hash(user_id, course_id, pdf.sha256)
            if raced is None:
                raise
            return UploadResult(document=raced, created=False, message="This file has just been uploaded.")
        except Exception:
            self._files.delete(document.storage_key)  # never leave an orphaned file behind
            raise
        processed = self._process(document, data, progress)
        return UploadResult(document=processed, created=True, message=self._status_message(processed))

    def reindex(self, user_id: str, document_id: str, progress: Progress = _no_progress) -> Document:
        document = self._documents.get(user_id, document_id)
        if not self._files.exists(document.storage_key):
            raise NotFoundError("stored file missing", user_message="The original file is no longer stored, "
                                "so it cannot be re-indexed. Please upload it again.")
        progress(0.02, "Removing the old index entries")
        self._remove_vectors(user_id, document)
        return self._process(document, self._files.read(document.storage_key), progress)

    def delete(self, user_id: str, document_id: str) -> None:
        document = self._documents.get(user_id, document_id)
        self._remove_vectors(user_id, document)
        self._documents.soft_delete(user_id, document_id, self._clock.now())
        self._files.delete(document.storage_key)
        self._refresh_course_index_info(user_id, str(document.course_id))
        logger.info("document deleted", extra={"user_id": user_id, "document_id": document_id})

    def delete_course_content(self, user_id: str, course_id: str) -> None:
        """Remove every document, chunk, stored file and the index of a course (used when deleting it)."""
        now = self._clock.now()
        for document in self._documents.list_for_course(user_id, course_id):
            self._documents.soft_delete(user_id, document.id, now)
            self._files.delete(document.storage_key)
        self._chunks.delete_for_course(user_id, course_id)
        self._store.delete_index(user_id, course_id)

    # -- pipeline --------------------------------------------------------------------------------
    def _process(self, document: Document, data: bytes, progress: Progress) -> Document:
        user_id, course_id, doc_id = str(document.user_id), str(document.course_id), str(document.id)
        s = self._settings
        self._documents.update_status(user_id, doc_id, "processing", self._clock.now())
        try:
            self._index.ensure_consistent(user_id, course_id)
            progress(0.1, "Extracting text")
            extraction = extract_pdf(data)
            verdict = classify_extraction(extraction, min_chars_per_page=s.ocr_min_chars_per_page,
                                          scanned_ratio=s.ocr_scanned_page_ratio)
            if verdict == "ocr_required":
                return self._documents.update_status(
                    user_id, doc_id, "ocr_required", self._clock.now(), page_count=extraction.page_count,
                    error="This PDF looks like scanned images without a text layer. Run it through OCR "
                          "(for example, “Make searchable” in a PDF tool) and upload it again.")
            if verdict == "empty":
                return self._documents.update_status(user_id, doc_id, "failed", self._clock.now(),
                                                     page_count=extraction.page_count,
                                                     error="No extractable text was found in this PDF.")
            progress(0.2, "Splitting into passages")
            pages = clean_pages(extraction.pages)
            pieces = chunk_pages(pages, size=s.chunk_size_tokens, overlap=s.chunk_overlap_tokens,
                                 count=self._embedder.count_tokens)
            if not pieces:
                return self._documents.update_status(user_id, doc_id, "failed", self._clock.now(),
                                                     page_count=extraction.page_count,
                                                     error="No usable text remained after cleaning this PDF.")
            texts = [p.text for p in pieces]
            vectors = self._embed(texts, progress)
            progress(0.88, "Tagging topics")
            course = self._courses.get(user_id, course_id)
            tags = TopicTagger(self._embedder, course.topics, min_score=s.topic_tag_min_score).tag(texts, vectors)
            vector_ids = self._courses.allocate_vector_ids(user_id, course_id, len(pieces))
            now = self._clock.now()
            chunks = [DocumentChunk(user_id=document.user_id, course_id=document.course_id, document_id=document.id,
                                    vector_id=vid, chunk_index=p.index, page_start=p.page_start,
                                    page_end=p.page_end, text=p.text, token_count=p.token_count,
                                    topic_ids=topics, injection_flags=scan_for_injection(p.text), created_at=now)
                      for p, vid, topics in zip(pieces, vector_ids, tags, strict=True)]
            flagged = sum(bool(c.injection_flags) for c in chunks)
            if flagged:
                logger.warning("instruction-like text in document", extra={
                    "user_id": user_id, "document_id": doc_id, "flagged_chunks": flagged})
            progress(0.92, "Saving the index")
            self._chunks.insert_many(chunks)
            self._store.add(user_id, course_id, list(vector_ids), vectors)
            self._refresh_course_index_info(user_id, course_id)
            topic_ids = sorted({t for c in chunks for t in c.topic_ids})
            result = self._documents.update_status(
                user_id, doc_id, "indexed", self._clock.now(), page_count=extraction.page_count,
                chunk_count=len(chunks), topic_ids=topic_ids, embedding_model=self._embedder.model_name,
                chunking=ChunkingInfo(size_tokens=s.chunk_size_tokens, overlap_tokens=s.chunk_overlap_tokens,
                                      version=CHUNKER_VERSION))
            progress(1.0, "Done")
            logger.info("document indexed", extra={"user_id": user_id, "document_id": doc_id,
                                                   "chunks": len(chunks), "pages": extraction.page_count})
            return result
        except Exception as exc:
            logger.exception("document processing failed", extra={"user_id": user_id, "document_id": doc_id})
            try:
                self._remove_vectors(user_id, document)
            except Exception:  # the index may be the thing that failed; the next access rebuilds it
                logger.exception("cleanup after failed processing also failed", extra={"document_id": doc_id})
            message = exc.user_message if isinstance(exc, AppError) else (
                "Processing failed unexpectedly. Try re-indexing; if it keeps failing, "
                "re-save the PDF and upload it again.")
            return self._documents.update_status(user_id, doc_id, "failed", self._clock.now(), error=message)

    def _embed(self, texts: list[str], progress: Progress) -> np.ndarray:
        parts = []
        for start in range(0, len(texts), EMBED_BATCH):
            parts.append(self._embedder.embed_documents(texts[start:start + EMBED_BATCH]))
            done = min(len(texts), start + EMBED_BATCH)
            progress(0.25 + 0.6 * done / len(texts), f"Embedding passages ({done}/{len(texts)})")
        return np.vstack(parts)

    def _remove_vectors(self, user_id: str, document: Document) -> None:
        vector_ids = self._chunks.delete_for_document(user_id, document.id)
        if vector_ids:
            self._store.remove(user_id, str(document.course_id), vector_ids)

    def _refresh_course_index_info(self, user_id: str, course_id: str) -> None:
        self._courses.update_vector_index_info(user_id, course_id,
                                               chunk_count=self._chunks.count_for_course(user_id, course_id),
                                               embedding_model=self._embedder.model_name, built_at=self._clock.now())

    @staticmethod
    def _status_message(document: Document) -> str:
        return {
            "indexed": f"Indexed “{document.original_filename}”: {document.page_count} pages, "
                       f"{document.chunk_count} passages.",
            "ocr_required": document.error or "This PDF needs OCR before it can be indexed.",
            "failed": document.error or "Processing failed.",
        }.get(document.status, document.status)