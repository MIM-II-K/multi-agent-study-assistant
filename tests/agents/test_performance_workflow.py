"""analyse_performance through the orchestrator, and the analysis step after a quiz submission."""

from __future__ import annotations

import itertools

import pytest
from bson import ObjectId

from app.container import AppContainer
from app.llm.errors import LLMQuotaExhausted, LLMTimeout
from app.llm.fake import FakeLLM
from app.models.course import Course
from app.schemas.performance import InsightDraft, InsightsDraft, PerformanceReport
from app.schemas.quiz import QuestionDraft, QuizDraft
from app.schemas.workflow import WorkflowRequest

PRACTICE = InsightsDraft(insights=[InsightDraft(kind="practice_more", topic_id=None, text="Take another quiz soon.",
                                                evidence={"attempts": 1})])


_numbers = itertools.count(1)


def quiz_draft() -> QuizDraft:
    """A fresh question each time: the Quiz Agent rightly refuses repeats."""
    i = next(_numbers)
    return QuizDraft(questions=[QuestionDraft(
        topic_id="bfs", stem=f"Which data structure does breadth-first search use, case {i}?",
        options=[f"A queue {i}", f"A stack {i}", f"A heap {i}", f"A trie {i}"], correct_option="A",
        explanation="BFS uses a queue [S1].", source_ids=["S1"])])


def take_quiz(c: AppContainer, fake_llm: FakeLLM, uid: str, course: Course, *, right: bool = True):  # noqa: ANN201
    fake_llm.queue(quiz_draft())
    quiz = c.quiz.generate(uid, str(course.id), topic_ids=["bfs"], question_count=1).result
    key = c.repos.quizzes.get_with_answers(uid, quiz.quiz_id).questions[0].correct_key
    answer = key if right else next(k for k in "ABCD" if k != key)
    return c.quiz.submit(uid, quiz.quiz_id, {"q1": answer}, started_at=c.clock.now(), attempt_no=1)


def analyse(c: AppContainer, uid: str, course_id: str, insights: bool = True):  # noqa: ANN201
    return c.orchestrator.run(WorkflowRequest(request_type="analyse_performance", user_id=uid, course_id=course_id,
                                              payload={"generate_insights": insights}))


def trace(c: AppContainer, uid: str, run_id: str) -> list[tuple[str, int, str]]:
    return [(log.node, log.attempt, log.status) for log in c.repos.execution_logs.list_for_run(uid, run_id)]


def test_submission_returns_the_updated_report(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                               indexed_course: Course) -> None:
    first = take_quiz(container, fake_llm, uid, indexed_course, right=False)
    assert first.performance.overall.accuracy == 0.0
    second = take_quiz(container, fake_llm, uid, indexed_course, right=True)
    report = second.performance
    assert isinstance(report, PerformanceReport) and report.insights_source == "rules"
    assert (report.overall.attempts, report.overall.accuracy) == (2, 0.5)
    assert report.last_attempt_id == second.result.attempt_id
    assert container.performance.verify(uid, str(indexed_course.id))


def test_analyse_path_with_ai_insights(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                       indexed_course: Course) -> None:
    take_quiz(container, fake_llm, uid, indexed_course)
    fake_llm.queue(PRACTICE)
    response = analyse(container, uid, str(indexed_course.id))
    assert response.status == "ok" and isinstance(response.result, PerformanceReport)
    assert response.result.insights_source == "ai" and response.result.insights[0].text == "Take another quiz soon."
    assert trace(container, uid, response.run_id) == [("validate_request", 1, "success"),
                                                       ("analyse_performance", 1, "success"),
                                                       ("finalize", 1, "success")]
    log = container.repos.execution_logs.list_for_run(uid, response.run_id)[1]
    assert log.agent == "performance" and log.llm.prompt_tokens > 0


def test_transient_errors_are_retried(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                      indexed_course: Course) -> None:
    take_quiz(container, fake_llm, uid, indexed_course)
    fake_llm.queue(LLMTimeout("slow"), PRACTICE)
    response = analyse(container, uid, str(indexed_course.id))
    assert response.status == "ok" and response.result.insights_source == "ai"
    assert ("analyse_performance", 1, "retry") in trace(container, uid, response.run_id)


def test_used_up_quota_falls_back_to_standard_insights(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                       indexed_course: Course) -> None:
    take_quiz(container, fake_llm, uid, indexed_course)
    requests_before = len(fake_llm.requests)
    fake_llm.queue(LLMQuotaExhausted("429", user_message="The AI service's request limit has been reached."))
    response = analyse(container, uid, str(indexed_course.id))
    assert response.status == "partial" and response.error.code == "llm_quota_exhausted"
    assert isinstance(response.result, PerformanceReport) and response.result.insights_source == "rules"
    assert any("Standard insights are shown" in w for w in response.warnings)
    assert len(fake_llm.requests) == requests_before + 1  # not retried
    assert ("analyse_performance", 1, "fallback") in trace(container, uid, response.run_id)


def test_a_failing_analysis_never_loses_the_grade(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                  indexed_course: Course, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(container.performance_agent, "analyse", broken)
    response = take_quiz(container, fake_llm, uid, indexed_course)
    assert response.status == "ok" and response.result.correct == 1 and response.performance is None
    assert any("couldn't be updated" in w for w in response.warnings)
    assert container.repos.attempts.count_for_user(uid) == 1
    failed = analyse(container, uid, str(indexed_course.id), insights=False)
    assert failed.status == "error" and failed.error.code == "analysis_failed"


def test_page_reads_reuse_the_saved_report(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                           indexed_course: Course) -> None:
    take_quiz(container, fake_llm, uid, indexed_course)
    count = container.db["performance_summaries"].count_documents({})
    first = container.performance.current(uid, str(indexed_course.id))
    again = container.performance.current(uid, str(indexed_course.id))
    assert isinstance(first, PerformanceReport) and first == again
    assert container.db["performance_summaries"].count_documents({}) == count  # browsing saves nothing


def test_another_students_course_is_not_found(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                              indexed_course: Course) -> None:
    take_quiz(container, fake_llm, uid, indexed_course)
    response = analyse(container, str(ObjectId()), str(indexed_course.id))
    assert response.status == "error" and response.error.code == "not_found"