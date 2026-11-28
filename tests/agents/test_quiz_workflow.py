"""generate_quiz and submit_quiz through the orchestrator: paths, topic checks, retrieval per topic, retries, traces."""

from __future__ import annotations

import pytest
from bson import ObjectId

from app.container import AppContainer
from app.llm.errors import LLMQuotaExhausted, LLMTimeout
from app.llm.fake import FakeLLM
from app.models.course import Course
from app.schemas.course import CourseInput, TopicInput
from app.schemas.quiz import QuestionDraft, QuizDraft
from app.schemas.workflow import WorkflowRequest


def one_question(topic: str = "bfs") -> QuizDraft:
    return QuizDraft(questions=[QuestionDraft(
        topic_id=topic, stem="Which data structure does breadth-first search use?",
        options=["A queue", "A stack", "A heap", "A trie"], correct_option="A",
        explanation="BFS uses a queue [S1].", source_ids=["S1"])])


def run(c: AppContainer, uid: str, course_id: str, request_type: str, **payload: object):  # noqa: ANN201
    return c.orchestrator.run(WorkflowRequest(request_type=request_type, user_id=uid, course_id=course_id,
                                              payload=payload))


def trace(c: AppContainer, uid: str, run_id: str) -> list[tuple[str, int, str]]:
    return [(log.node, log.attempt, log.status) for log in c.repos.execution_logs.list_for_run(uid, run_id)]


def test_generate_path_is_traced_with_tokens(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                             indexed_course: Course) -> None:
    fake_llm.queue(one_question())
    response = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"], question_count=1)
    assert response.status == "ok" and response.result.questions
    assert trace(container, uid, response.run_id) == [("validate_request", 1, "success"),
                                                       ("retrieve_context", 1, "success"),
                                                       ("generate_quiz", 1, "success"), ("finalize", 1, "success")]
    log = container.repos.execution_logs.list_for_run(uid, response.run_id)[2]
    assert log.agent == "quiz" and log.llm.prompt_tokens > 0


def test_submit_path_grades_and_updates_progress_without_llm(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                              indexed_course: Course) -> None:
    fake_llm.queue(one_question())
    quiz = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"], question_count=1).result
    requests_before = len(fake_llm.requests)
    response = run(container, uid, str(indexed_course.id), "submit_quiz", quiz_id=quiz.quiz_id, answers={"q1": "B"},
                   started_at=container.clock.now().isoformat(), attempt_no=1)
    assert response.status == "ok" and response.result.total == 1
    assert response.performance is not None and response.performance.overall.attempts == 1
    nodes = trace(container, uid, response.run_id)
    assert nodes == [("validate_request", 1, "success"), ("grade_quiz", 1, "success"),
                     ("analyse_performance", 1, "success"), ("finalize", 1, "success")]
    assert all(log.llm is None for log in container.repos.execution_logs.list_for_run(uid, response.run_id))
    assert len(fake_llm.requests) == requests_before


def test_refused_submission_skips_the_analysis(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                               indexed_course: Course) -> None:
    fake_llm.queue(one_question())
    quiz = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"], question_count=1).result
    payload = {"quiz_id": quiz.quiz_id, "answers": {}, "started_at": container.clock.now().isoformat(),
               "attempt_no": 1}
    run(container, uid, str(indexed_course.id), "submit_quiz", **payload)
    again = run(container, uid, str(indexed_course.id), "submit_quiz", **payload)
    assert again.status == "error" and again.error.code == "conflict" and again.performance is None
    assert [n[0] for n in trace(container, uid, again.run_id)] == ["validate_request", "grade_quiz", "finalize"]


def test_each_topic_gets_passages_and_source_ids_are_renumbered(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                                indexed_course: Course) -> None:
    fake_llm.queue(one_question())
    run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs", "dynamic-programming"],
        question_count=1)
    prompt = fake_llm.requests[0].messages[0].content
    assert prompt.count("<source ") >= 2
    assert 'id="S1"' in prompt and 'id="S2"' in prompt
    assert "queue" in prompt and "Memoisation" in prompt  # page 1 (BFS) and page 3 (DP) are both there
    assert "- bfs: BFS (breadth-first search with a queue)" in prompt


@pytest.mark.parametrize("topic_ids, message", [
    (["graphs"], "not in this course"),
    ([], "incomplete or invalid"),
])
def test_bad_topics_are_rejected_before_any_agent(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                  indexed_course: Course, topic_ids: list[str], message: str) -> None:
    response = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=topic_ids)
    assert response.status == "error" and message in response.error.message and fake_llm.requests == []


def test_course_without_topics(container: AppContainer, fake_llm: FakeLLM, uid: str) -> None:
    course = container.courses.create(uid, CourseInput(name="No topics"))
    response = run(container, uid, str(course.id), "generate_quiz", topic_ids=["x"])
    assert response.status == "error" and "Add topics to this course" in response.error.message


def test_topics_without_material(container: AppContainer, fake_llm: FakeLLM, uid: str, indexed_course: Course) -> None:
    container.courses.update(uid, str(indexed_course.id), CourseInput(name="Algorithms", topics=[
        TopicInput(name="BFS", description="breadth-first search with a queue"),
        TopicInput(name="Compilers", description="lexers parsers grammars")]))
    fake_llm.queue(one_question())
    partly = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs", "compilers"],
                 question_count=1)
    assert partly.status == "ok"
    assert any("No material was found for “Compilers”" in w for w in partly.result.warnings)
    assert "compilers" not in fake_llm.requests[0].messages[0].content
    none = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["compilers"])
    assert none.status == "error" and "No indexed material was found" in none.error.message
    assert len(fake_llm.requests) == 1


def test_transient_errors_are_retried(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                      indexed_course: Course) -> None:
    fake_llm.queue(LLMTimeout("slow"), one_question())
    response = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"], question_count=1)
    assert response.status == "ok"
    assert ("generate_quiz", 1, "retry") in trace(container, uid, response.run_id)


def test_used_up_quota_is_a_clear_error_without_retries(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                        indexed_course: Course) -> None:
    fake_llm.queue(LLMQuotaExhausted("429", user_message="The AI service's request limit has been reached."))
    response = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"], question_count=1)
    assert response.status == "error" and response.error.code == "llm_quota_exhausted"
    assert response.error.message.startswith("The AI service's request limit") and len(fake_llm.requests) == 1


def test_another_students_course_or_quiz_is_not_found(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                      indexed_course: Course) -> None:
    fake_llm.queue(one_question())
    quiz = run(container, uid, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"], question_count=1).result
    other = str(ObjectId())
    theirs = container.courses.create(other, CourseInput(name="Theirs", topics=[TopicInput(name="BFS")]))
    assert run(container, other, str(indexed_course.id), "generate_quiz", topic_ids=["bfs"]).error.code == "not_found"
    # Submitting my quiz id under their own course still can't reach my quiz.
    stolen = run(container, other, str(theirs.id), "submit_quiz", quiz_id=quiz.quiz_id, answers={},
                 started_at=container.clock.now().isoformat(), attempt_no=1)
    assert stolen.status == "error" and stolen.error.code == "not_found"
    assert len(fake_llm.requests) == 1