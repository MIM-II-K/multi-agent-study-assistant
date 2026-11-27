"""Student data isolation: student B must never read or change student A's records.

Every repository read and write is attempted with B's user id against A's record ids. All must behave
as if the record does not exist.
"""

from __future__ import annotations

import pytest
from bson import ObjectId

from app.container import AppContainer
from app.core.errors import NotFoundError
from app.models.conversation import Conversation, Message
from tests.conftest import T0
from tests.factories import make_attempt, make_chunk, make_course, make_document, make_plan, make_quiz


@pytest.fixture
def a_data(container: AppContainer) -> dict:
    a = ObjectId()
    r = container.repos
    course = r.courses.create(make_course(a))
    doc = r.documents.create(make_document(a, course.id))
    r.chunks.insert_many([make_chunk(a, course.id, doc.id, 1)])
    quiz = r.quizzes.create(make_quiz(a, course.id))
    attempt = r.attempts.insert(make_attempt(a, quiz, ["A", "B"]))
    plan = r.study_plans.activate_new_version(make_plan(a, course.id), T0)
    conv = r.conversations.create(Conversation(user_id=a, course_id=course.id, title="t", created_at=T0,
                                               updated_at=T0))
    return dict(a=a, course=course, doc=doc, quiz=quiz, attempt=attempt, plan=plan, conv=conv)


def test_reads_by_another_student_find_nothing(container: AppContainer, a_data: dict) -> None:
    b = ObjectId()
    r, d = container.repos, a_data
    not_found_calls = [
        lambda: r.courses.get(b, d["course"].id),
        lambda: r.documents.get(b, d["doc"].id),
        lambda: r.quizzes.get_view(b, d["quiz"].id),
        lambda: r.quizzes.get_with_answers(b, d["quiz"].id),
        lambda: r.attempts.get(b, d["attempt"].id),
        lambda: r.study_plans.get(b, d["plan"].id),
        lambda: r.conversations.get(b, d["conv"].id),
    ]
    for call in not_found_calls:
        with pytest.raises(NotFoundError):
            call()
    assert r.courses.list(b) == []
    assert r.documents.list_for_course(b, d["course"].id) == []
    assert r.documents.find_by_hash(b, d["course"].id, d["doc"].content_sha256) is None
    assert r.chunks.get_by_vector_ids(b, d["course"].id, [1]) == []
    assert r.chunks.count_for_course(b, d["course"].id) == 0
    assert r.quizzes.recent_fingerprints(b, d["course"].id) == set()
    assert r.attempts.list_for_course(b, d["course"].id) == []
    assert r.study_plans.get_active(b, d["course"].id) is None
    assert r.conversations.list_for_course(b, d["course"].id) == []


def test_writes_by_another_student_change_nothing(container: AppContainer, a_data: dict) -> None:
    b = ObjectId()
    r, d = container.repos, a_data
    write_calls = [
        lambda: r.courses.soft_delete(b, d["course"].id, T0),
        lambda: r.courses.allocate_vector_ids(b, d["course"].id, 5),
        lambda: r.courses.update_details(b, d["course"].id, name="x", code=None, description="",
                                         exam_date=None, at=T0),
        lambda: r.documents.update_status(b, d["doc"].id, "failed", T0),
        lambda: r.documents.soft_delete(b, d["doc"].id, T0),
        lambda: r.quizzes.set_status(b, d["quiz"].id, "abandoned"),
        lambda: r.study_plans.update_item_status(b, d["plan"].id, "i1", "done", T0),
        lambda: r.conversations.append(b, d["conv"].id, Message(role="user", content="hi", at=T0)),
    ]
    for call in write_calls:
        with pytest.raises(NotFoundError):
            call()
    assert r.chunks.delete_for_document(b, d["doc"].id) == []

    a = d["a"]
    assert r.courses.get(a, d["course"].id).vector_index.next_vector_id == 1
    assert r.documents.get(a, d["doc"].id).status == "uploaded"
    assert r.chunks.count_for_course(a, d["course"].id) == 1
    assert r.quizzes.get_view(a, d["quiz"].id).status == "ready"
    assert r.study_plans.get(a, d["plan"].id).items[0].status == "not_started"
    assert r.conversations.get(a, d["conv"].id).messages == []


def test_scoped_filter_refuses_user_id_override(container: AppContainer) -> None:
    with pytest.raises(ValueError, match="user_id"):
        container.repos.courses._scoped(ObjectId(), {"user_id": ObjectId()})