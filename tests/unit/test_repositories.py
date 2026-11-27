"""Repository behaviour on mongomock (indexes included; $jsonSchema validators are covered by -m mongo)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from bson import ObjectId

from app.container import AppContainer
from app.core.errors import ConflictError, NotFoundError
from app.database.schema import ALL_COLLECTIONS
from app.models.conversation import Conversation, Message
from app.models.course import Topic
from app.models.execution_log import AgentExecutionLog
from app.models.performance import OverallStats, PerformanceSummary, SummarySource
from app.models.user import User
from tests.conftest import T0
from tests.factories import (
    make_attempt,
    make_chunk,
    make_course,
    make_document,
    make_plan,
    make_quiz,
)


@pytest.fixture
def uid() -> ObjectId:
    return ObjectId()


def test_schema_creates_all_collections(container: AppContainer) -> None:
    assert set(ALL_COLLECTIONS) <= set(container.db.list_collection_names())


class TestUsers:
    def _user(self, email: str = "Ann@Example.com") -> User:
        return User(email=email, password_hash="$2b$04$" + "x" * 53, display_name="Ann",
                    created_at=T0, updated_at=T0)

    def test_email_unique_case_insensitive(self, container: AppContainer) -> None:
        container.repos.users.create(self._user())
        with pytest.raises(ConflictError):
            container.repos.users.create(self._user("ann@example.com"))
        assert container.repos.users.find_by_email(" ANN@example.com ") is not None

    def test_failure_counter_locks_then_success_resets(self, container: AppContainer) -> None:
        users = container.repos.users
        user = users.create(self._user())
        lock_until = T0 + timedelta(minutes=15)
        for _ in range(2):
            u = users.record_login_failure(user.id, T0, lock_threshold=3, locked_until=lock_until)
            assert u.locked_until is None
        u = users.record_login_failure(user.id, T0, lock_threshold=3, locked_until=lock_until)
        assert u.locked_until == lock_until and u.failed_logins == 0
        users.record_login_success(user.id, T0)
        assert users.get(user.id).locked_until is None


class TestCourses:
    def test_crud_and_duplicate_names(self, container: AppContainer, uid: ObjectId) -> None:
        courses = container.repos.courses
        c = courses.create(make_course(uid))
        with pytest.raises(ConflictError):
            courses.create(make_course(uid))
        courses.create(make_course(ObjectId()))  # same name, other student: fine
        updated = courses.update_details(uid, c.id, name="Algorithms II", code="CS201", description="d",
                                         exam_date=None, at=T0)
        assert (updated.name, updated.code) == ("Algorithms II", "CS201")
        courses.set_topics(uid, c.id, [Topic(topic_id="dp", name="Dynamic programming")], T0)
        assert [t.topic_id for t in courses.get(uid, c.id).topics] == ["dp"]

    def test_soft_delete_frees_name_and_hides_course(self, container: AppContainer, uid: ObjectId) -> None:
        courses = container.repos.courses
        c = courses.create(make_course(uid))
        courses.soft_delete(uid, c.id, T0)
        with pytest.raises(NotFoundError):
            courses.get(uid, c.id)
        assert courses.list(uid) == []
        courses.create(make_course(uid))  # the partial unique index ignores deleted courses

    def test_rename_into_existing_name_conflicts(self, container: AppContainer, uid: ObjectId) -> None:
        courses = container.repos.courses
        courses.create(make_course(uid, "A"))
        b = courses.create(make_course(uid, "B"))
        with pytest.raises(ConflictError):
            courses.update_details(uid, b.id, name="A", code=None, description="", exam_date=None, at=T0)

    def test_vector_id_allocation_is_contiguous(self, container: AppContainer, uid: ObjectId) -> None:
        courses = container.repos.courses
        c = courses.create(make_course(uid))
        assert courses.allocate_vector_ids(uid, c.id, 3) == range(1, 4)
        assert courses.allocate_vector_ids(uid, c.id, 2) == range(4, 6)


class TestDocumentsAndChunks:
    def test_duplicate_upload_per_course(self, container: AppContainer, uid: ObjectId) -> None:
        docs = container.repos.documents
        course_a, course_b = ObjectId(), ObjectId()
        d = docs.create(make_document(uid, course_a))
        with pytest.raises(ConflictError):
            docs.create(make_document(uid, course_a))
        docs.create(make_document(uid, course_b))  # same file in another course is allowed
        assert docs.find_by_hash(uid, course_a, d.content_sha256).id == d.id
        docs.soft_delete(uid, d.id, T0)
        docs.create(make_document(uid, course_a))  # re-upload after delete is allowed

    def test_status_updates(self, container: AppContainer, uid: ObjectId) -> None:
        docs = container.repos.documents
        d = docs.create(make_document(uid, ObjectId()))
        d = docs.update_status(uid, d.id, "indexed", T0, page_count=12, chunk_count=40, topic_ids=["graphs"])
        assert (d.status, d.page_count, d.chunk_count, d.indexed_at) == ("indexed", 12, 40, T0)
        assert docs.count_for_user(uid, status="indexed") == 1

    def test_chunks_by_vector_id_keep_rank_order(self, container: AppContainer, uid: ObjectId) -> None:
        chunks = container.repos.chunks
        course, doc = ObjectId(), ObjectId()
        chunks.insert_many([make_chunk(uid, course, doc, v) for v in (1, 2, 3)])
        assert [c.vector_id for c in chunks.get_by_vector_ids(uid, course, [3, 99, 1])] == [3, 1]
        assert chunks.count_for_course(uid, course) == 3
        assert sorted(chunks.delete_for_document(uid, doc)) == [1, 2, 3]
        assert chunks.count_for_course(uid, course) == 0


class TestQuizzes:
    def test_view_never_contains_answers(self, container: AppContainer, uid: ObjectId) -> None:
        quiz = container.repos.quizzes.create(make_quiz(uid, ObjectId()))
        view = container.repos.quizzes.get_view(uid, quiz.id)
        dumped = view.model_dump_json()
        for leaked in ("correct_key", "explanation", "fingerprint", "source_chunk_ids", "option_rationales"):
            assert leaked not in dumped
        assert len(view.questions) == 2
        assert container.repos.quizzes.get_with_answers(uid, quiz.id).questions[0].correct_key == "A"

    def test_attempts_are_append_only_and_numbered(self, container: AppContainer, uid: ObjectId) -> None:
        quiz = container.repos.quizzes.create(make_quiz(uid, ObjectId()))
        attempts = container.repos.attempts
        assert attempts.next_attempt_no(uid, quiz.id) == 1
        attempts.insert(make_attempt(uid, quiz, ["A", "B"]))
        assert attempts.next_attempt_no(uid, quiz.id) == 2
        with pytest.raises(ConflictError):  # unique (quiz_id, attempt_no)
            attempts.insert(make_attempt(uid, quiz, ["A", "A"], attempt_no=1))
        attempts.insert(make_attempt(uid, quiz, ["A", "A"], attempt_no=2, submitted_at=T0 + timedelta(hours=1)))
        history = attempts.list_for_course(uid, quiz.course_id)
        assert [a.attempt_no for a in history] == [1, 2]
        assert not hasattr(attempts, "update") and not hasattr(attempts, "delete")

    def test_recent_fingerprints(self, container: AppContainer, uid: ObjectId) -> None:
        course = ObjectId()
        quiz = container.repos.quizzes.create(make_quiz(uid, course, n=3))
        assert container.repos.quizzes.recent_fingerprints(uid, course) == {q.fingerprint for q in quiz.questions}


class TestStudyPlans:
    def test_versioning_keeps_one_active_and_history(self, container: AppContainer, uid: ObjectId) -> None:
        plans = container.repos.study_plans
        course = ObjectId()
        v1 = plans.activate_new_version(make_plan(uid, course, 1), T0)
        v2 = plans.activate_new_version(make_plan(uid, course, 2), T0)
        assert plans.get_active(uid, course).id == v2.id
        assert v2.supersedes_id == v1.id
        assert [p.status for p in plans.history(uid, course)] == ["active", "superseded"]

    def test_stale_version_is_rejected(self, container: AppContainer, uid: ObjectId) -> None:
        plans = container.repos.study_plans
        course = ObjectId()
        plans.activate_new_version(make_plan(uid, course, 1), T0)
        with pytest.raises(ConflictError):
            plans.activate_new_version(make_plan(uid, course, 1), T0)
        assert plans.get_active(uid, course).version == 1

    def test_item_completion(self, container: AppContainer, uid: ObjectId) -> None:
        plans = container.repos.study_plans
        plan = plans.activate_new_version(make_plan(uid, ObjectId(), 1), T0)
        updated = plans.update_item_status(uid, plan.id, "i1", "done", T0)
        assert updated.items[0].status == "done" and updated.items[0].completed_at == T0
        assert updated.change_log[-1].change == "item i1 -> done"
        with pytest.raises(NotFoundError):
            plans.update_item_status(uid, plan.id, "missing", "done", T0)


class TestAnalyticsAndConversations:
    def test_latest_summary(self, container: AppContainer, uid: ObjectId) -> None:
        course = ObjectId()
        repo = container.repos.performance
        assert repo.latest(uid, course) is None
        for minutes in (0, 10):
            repo.insert(PerformanceSummary(user_id=uid, course_id=course, algorithm_version="v1",
                                           computed_at=T0 + timedelta(minutes=minutes),
                                           source=SummarySource(attempt_count=minutes),
                                           overall=OverallStats(attempts=minutes, questions=0)))
        assert repo.latest(uid, course).source.attempt_count == 10

    def test_execution_logs(self, container: AppContainer, uid: ObjectId) -> None:
        logs = [AgentExecutionLog(run_id="r1", user_id=uid, workflow="ask_question", node=n, status="success",
                                  started_at=T0 + timedelta(seconds=i), duration_ms=5)
                for i, n in enumerate(["validate_request", "retrieve_context"])]
        container.repos.execution_logs.insert_many(logs)
        assert [log.node for log in container.repos.execution_logs.list_for_run(uid, "r1")] == \
            ["validate_request", "retrieve_context"]

    def test_conversation_append(self, container: AppContainer, uid: ObjectId) -> None:
        repo = container.repos.conversations
        conv = repo.create(Conversation(user_id=uid, course_id=ObjectId(), title="Graphs",
                                        created_at=T0, updated_at=T0))
        later = T0 + timedelta(minutes=1)
        repo.append(uid, conv.id, Message(role="user", content="What is BFS?", at=later))
        stored = repo.get(uid, conv.id)
        assert [m.content for m in stored.messages] == ["What is BFS?"] and stored.updated_at == later
        listed = repo.list_for_course(uid, conv.course_id)
        assert len(listed) == 1 and len(listed[0].messages) == 1