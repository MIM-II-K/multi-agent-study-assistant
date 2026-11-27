"""Course and document services end to end on mongomock, the hashing embedder and a temp data dir."""

from __future__ import annotations

import shutil

import pytest
from bson import ObjectId

from app.container import AppContainer, build_container
from app.core.errors import ConflictError, InvalidInputError, NotFoundError
from app.models.course import Course
from app.schemas.course import CourseInput, TopicInput, build_topics
from tests.pdfs import MALICIOUS_TEXT, blank_pdf, corrupt_pdf, scanned_pdf, text_pdf


@pytest.fixture
def uid() -> str:
    return str(ObjectId())


@pytest.fixture
def course(container: AppContainer, uid: str) -> Course:
    return container.courses.create(uid, CourseInput(name="Algorithms", topics=[
        TopicInput(name="BFS", description="breadth-first search with a queue"),
        TopicInput(name="DFS", description="depth-first search with a stack"),
        TopicInput(name="Dynamic programming", description="memoisation of overlapping subproblems")]))


def upload(c: AppContainer, uid: str, course: Course, data: bytes | None = None, name: str = "lecture4.pdf"):  # noqa: ANN201
    return c.documents.upload(uid, str(course.id), name, data or text_pdf())


class TestCourses:
    def test_create_with_topics(self, course: Course) -> None:
        assert [t.topic_id for t in course.topics] == ["bfs", "dfs", "dynamic-programming"]

    def test_topic_ids_stay_stable_on_edit(self, container: AppContainer, uid: str, course: Course) -> None:
        updated = container.courses.update(uid, str(course.id), CourseInput(name="Algorithms I", topics=[
            TopicInput(name="Dynamic programming", description="dp"), TopicInput(name="Graphs")]))
        assert [(t.topic_id, t.name) for t in updated.topics] == [("dynamic-programming", "Dynamic programming"),
                                                                  ("graphs", "Graphs")]

    def test_new_topic_never_reuses_a_retired_id(self) -> None:
        from app.models.course import Topic

        existing = [Topic(topic_id="graphs", name="Graphs")]
        assert build_topics([TopicInput(name="GRAPHS")], existing)[0].topic_id == "graphs"  # same name, any case
        assert build_topics([TopicInput(name="graphs!")], existing)[0].topic_id == "graphs-2"  # new name
        assert build_topics([TopicInput(name="Graphs (part 2)"), TopicInput(name="Graphs-")],
                            existing)[1].topic_id == "graphs-2"

    def test_duplicate_course_and_topic_names(self, container: AppContainer, uid: str, course: Course) -> None:
        with pytest.raises(ConflictError):
            container.courses.create(uid, CourseInput(name="Algorithms"))
        with pytest.raises(ValueError, match="unique"):
            CourseInput(name="X", topics=[TopicInput(name="BFS"), TopicInput(name="bfs")])


class TestUploadPipeline:
    def test_indexes_with_pages_topics_and_course_stats(self, container: AppContainer, uid: str,
                                                        course: Course) -> None:
        result = upload(container, uid, course)
        doc = result.document
        assert result.created and doc.status == "indexed" and doc.error is None
        assert (doc.page_count, doc.chunk_count) == (3, 3)
        assert doc.chunking.size_tokens == 64 and doc.embedding_model == "hashing-384"
        chunks = container.repos.chunks.list_for_document(uid, doc.id)
        assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 2), (3, 3)]
        assert "bfs" in chunks[0].topic_ids and "dynamic-programming" in chunks[2].topic_ids
        assert set(doc.topic_ids) >= {"bfs", "dynamic-programming"}
        stored_course = container.courses.get(uid, str(course.id))
        assert stored_course.vector_index.chunk_count == 3
        assert container.vector_store.count(uid, str(course.id)) == 3
        assert container.files.exists(doc.storage_key)

    def test_duplicate_upload_returns_existing(self, container: AppContainer, uid: str, course: Course) -> None:
        data = text_pdf()  # each build has a fresh PDF id, so reuse the same bytes
        first = upload(container, uid, course, data)
        second = upload(container, uid, course, data, name="copy.pdf")
        assert not second.created and second.document.id == first.document.id
        assert "already in this course" in second.message
        assert container.vector_store.count(uid, str(course.id)) == 3

    @pytest.mark.parametrize("data, status, message", [
        (scanned_pdf(), "ocr_required", "OCR"),
        (blank_pdf(), "failed", "No extractable text"),
    ])
    def test_unusable_pdfs_get_clear_status(self, container: AppContainer, uid: str, course: Course,
                                            data: bytes, status: str, message: str) -> None:
        doc = upload(container, uid, course, data).document
        assert doc.status == status and message in doc.error
        assert container.repos.chunks.count_for_course(uid, str(course.id)) == 0

    def test_invalid_files_are_rejected_before_storage(self, container: AppContainer, uid: str,
                                                       course: Course) -> None:
        with pytest.raises(InvalidInputError):
            upload(container, uid, course, corrupt_pdf())
        assert container.repos.documents.list_for_course(uid, course.id) == []

    def test_processing_failure_cleans_up(self, container: AppContainer, uid: str, course: Course,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
        def boom(*args: object, **kwargs: object) -> int:
            raise RuntimeError("disk full")

        monkeypatch.setattr(container.vector_store, "add", boom)
        doc = upload(container, uid, course).document
        assert doc.status == "failed" and "Processing failed unexpectedly" in doc.error
        assert "disk full" not in doc.error  # internals are logged, not shown
        assert container.repos.chunks.count_for_course(uid, str(course.id)) == 0

    def test_injection_text_is_flagged_but_kept(self, container: AppContainer, uid: str, course: Course) -> None:
        doc = upload(container, uid, course, text_pdf([["Shortest paths", MALICIOUS_TEXT]]), "evil.pdf").document
        chunks = container.repos.chunks.list_for_document(uid, doc.id)
        assert doc.status == "indexed" and "ignore_instructions" in chunks[0].injection_flags
        assert "Bellman-Ford" in chunks[0].text

    def test_progress_is_reported(self, container: AppContainer, uid: str, course: Course) -> None:
        seen: list[tuple[float, str]] = []
        container.documents.upload(uid, str(course.id), "l.pdf", text_pdf(), progress=lambda f, m: seen.append((f, m)))
        fractions = [f for f, _ in seen]
        assert fractions == sorted(fractions) and fractions[-1] == 1.0


class TestDeleteAndReindex:
    def test_delete_removes_vectors_chunks_and_file(self, container: AppContainer, uid: str, course: Course) -> None:
        keep = upload(container, uid, course, text_pdf([["Other", "Heaps support priority queues."]]), "o.pdf")
        doc = upload(container, uid, course).document
        container.documents.delete(uid, str(doc.id))
        assert container.vector_store.count(uid, str(course.id)) == keep.document.chunk_count
        assert container.repos.chunks.list_for_document(uid, doc.id) == []
        assert not container.files.exists(doc.storage_key)
        with pytest.raises(NotFoundError):
            container.documents.get(uid, str(doc.id))
        assert upload(container, uid, course).created  # can be uploaded again after deletion

    def test_reindex_rebuilds_the_document(self, container: AppContainer, uid: str, course: Course) -> None:
        doc = upload(container, uid, course).document
        old_ids = {c.vector_id for c in container.repos.chunks.list_for_document(uid, doc.id)}
        again = container.documents.reindex(uid, str(doc.id))
        new_ids = {c.vector_id for c in container.repos.chunks.list_for_document(uid, doc.id)}
        assert again.status == "indexed" and old_ids.isdisjoint(new_ids)
        assert container.vector_store.count(uid, str(course.id)) == 3

    def test_delete_course_removes_everything(self, container: AppContainer, uid: str, course: Course) -> None:
        doc = upload(container, uid, course).document
        container.courses.delete(uid, str(course.id))
        assert container.courses.list(uid) == []
        assert container.repos.chunks.count_for_course(uid, str(course.id)) == 0
        assert not container.files.exists(doc.storage_key)
        assert not container.vector_store.status(uid, str(course.id)).exists

    def test_topic_edit_retags_existing_passages(self, container: AppContainer, uid: str, course: Course) -> None:
        doc = upload(container, uid, course).document
        container.courses.update(uid, str(course.id), CourseInput(name="Algorithms", topics=[
            TopicInput(name="Knapsack", description="knapsack problem")]))
        chunks = container.repos.chunks.list_for_document(uid, doc.id)
        assert chunks[2].topic_ids == ["knapsack"] and chunks[0].topic_ids == []
        assert container.documents.get(uid, str(doc.id)).topic_ids == ["knapsack"]


class TestRetrievalAndRecovery:
    def test_retrieval_cites_the_right_document_and_page(self, container: AppContainer, uid: str,
                                                         course: Course) -> None:
        upload(container, uid, course)
        result = container.retrieval.search(uid, str(course.id), "Which traversal uses a queue?")
        top = result.passages[0]
        assert (top.document_name, top.page_start, top.source_id) == ("lecture4.pdf", 1, "S1")
        assert "queue" in top.text
        dp = container.retrieval.search(uid, str(course.id), "memoisation of overlapping subproblems")
        assert dp.passages[0].page_start == 3

    def test_unrelated_question_finds_nothing(self, container: AppContainer, uid: str, course: Course) -> None:
        upload(container, uid, course)
        assert not container.retrieval.search(uid, str(course.id), "French revolution taxation").found

    def test_document_filter(self, container: AppContainer, uid: str, course: Course) -> None:
        a = upload(container, uid, course).document
        b = upload(container, uid, course, text_pdf([["Queues", "A queue is first in, first out (FIFO)."]]),
                   "queues.pdf").document
        only_b = container.retrieval.search(uid, str(course.id), "queue", document_ids=[str(b.id)], min_score=0)
        assert {p.document_id for p in only_b.passages} == {str(b.id)}
        both = container.retrieval.search(uid, str(course.id), "queue", min_score=0)
        assert {p.document_id for p in both.passages} == {str(a.id), str(b.id)}

    def test_rebuilds_after_index_files_are_lost(self, container: AppContainer, uid: str, course: Course) -> None:
        upload(container, uid, course)
        shutil.rmtree(container.settings.indexes_dir)  # e.g. a fresh volume after redeploy
        restarted = build_container(container.settings, db=container.db, clock=container.clock,
                                    llm=container.llm, prepare_schema=False)
        result = restarted.retrieval.search(uid, str(course.id), "Which traversal uses a queue?")
        assert result.index_rebuilt and result.passages[0].page_start == 1
        assert restarted.vector_store.count(uid, str(course.id)) == 3

    def test_rebuilds_when_index_and_database_disagree(self, container: AppContainer, uid: str,
                                                       course: Course) -> None:
        upload(container, uid, course)
        container.vector_store.remove(uid, str(course.id), [1])  # simulate a crash between the two writes
        result = container.retrieval.search(uid, str(course.id), "Which traversal uses a queue?")
        assert result.index_rebuilt and container.vector_store.count(uid, str(course.id)) == 3

    def test_rebuilds_corrupt_index(self, container: AppContainer, uid: str, course: Course) -> None:
        upload(container, uid, course)
        index_file = container.settings.indexes_dir / uid / str(course.id) / "index.faiss"
        index_file.write_bytes(b"corrupt")
        restarted = build_container(container.settings, db=container.db, clock=container.clock, prepare_schema=False)
        assert restarted.retrieval.search(uid, str(course.id), "queue traversal").index_rebuilt

    def test_rebuilds_when_embedding_model_changes(self, container: AppContainer, uid: str, course: Course) -> None:
        upload(container, uid, course)
        manifest = container.settings.indexes_dir / uid / str(course.id) / "manifest.json"
        manifest.write_text(manifest.read_text().replace("hashing-384", "old-model"))
        # Rewriting the manifest also invalidates its checksum pairing only if the index changed; it didn't,
        # so the store reads it as healthy and the model mismatch is what triggers the rebuild.
        restarted = build_container(container.settings, db=container.db, clock=container.clock, prepare_schema=False)
        assert restarted.index.ensure_consistent(uid, str(course.id)) == "rebuilt"

    def test_empty_and_overlong_queries(self, container: AppContainer, uid: str, course: Course) -> None:
        with pytest.raises(InvalidInputError):
            container.retrieval.search(uid, str(course.id), "   ")
        with pytest.raises(InvalidInputError):
            container.retrieval.search(uid, str(course.id), "x" * 2001)


def test_another_student_cannot_upload_search_or_delete(container: AppContainer, uid: str, course: Course) -> None:
    doc = upload(container, uid, course).document
    other = str(ObjectId())
    with pytest.raises(NotFoundError):
        container.documents.upload(other, str(course.id), "x.pdf", text_pdf())
    with pytest.raises(NotFoundError):
        container.retrieval.search(other, str(course.id), "queue")
    with pytest.raises(NotFoundError):
        container.documents.delete(other, str(doc.id))
    with pytest.raises(NotFoundError):
        container.documents.reindex(other, str(doc.id))
    with pytest.raises(NotFoundError):
        container.courses.delete(other, str(course.id))
    with pytest.raises(NotFoundError):
        container.documents.list(other, str(course.id))
    assert container.documents.get(uid, str(doc.id)).status == "indexed"
    # The other student's own course and index stay separate.
    theirs = container.courses.create(other, CourseInput(name="Algorithms"))
    assert container.retrieval.search(other, str(theirs.id), "queue").passages == []