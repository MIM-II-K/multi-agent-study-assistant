"""Performance Analysis Agent: snapshots, rule insights, checked AI insights, staleness and reproducibility."""

from __future__ import annotations

from datetime import timedelta

import pytest
from bson import ObjectId

from app.agents.performance_agent import NO_VALID_AI_INSIGHTS, check_insight, rule_insights
from app.container import AppContainer
from app.llm.fake import FakeLLM
from app.models.attempt import QuestionResponse, QuizAttempt, Score, TopicScore
from app.models.course import Course
from app.schemas.course import CourseInput, TopicInput
from app.schemas.performance import InsightDraft, InsightsDraft, PerformanceRequest


def add_attempt(c: AppContainer, uid: str, course: Course, scores: list[tuple[str, int, int]], *, minutes: int,
                quiz_id: ObjectId | None = None, attempt_no: int = 1) -> QuizAttempt:
    responses = []
    for topic, correct, total in scores:
        for i in range(total):
            right = i < correct
            responses.append(QuestionResponse(question_id=f"q{len(responses) + 1}", topic_id=topic, difficulty="medium",
                                              selected_key="A" if right else "B", correct_key="A", is_correct=right))
    n = sum(r.is_correct for r in responses)
    at = c.clock.now() + timedelta(minutes=minutes)
    attempt = QuizAttempt(user_id=uid, course_id=course.id, quiz_id=quiz_id or ObjectId(), attempt_no=attempt_no,
                          started_at=at, submitted_at=at, responses=responses,
                          score=Score(correct=n, total=len(responses), percent=round(100 * n / len(responses), 1)),
                          by_topic=[TopicScore(topic_id=t, correct=k, total=m) for t, k, m in scores])
    return c.repos.attempts.insert(attempt)


@pytest.fixture
def history(container: AppContainer, uid: str, indexed_course: Course) -> Course:
    """BFS: 4 of 10 (weak). Dynamic programming: never quizzed."""
    add_attempt(container, uid, indexed_course, [("bfs", 2, 5)], minutes=1)
    add_attempt(container, uid, indexed_course, [("bfs", 2, 5)], minutes=2)
    return indexed_course


def analyse(c: AppContainer, uid: str, course: Course, insights: bool = False):  # noqa: ANN201
    return c.performance_agent.analyse(PerformanceRequest(user_id=uid, course_id=str(course.id),
                                                          generate_insights=insights))


def test_report_snapshot_and_rule_insights(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                           history: Course) -> None:
    report, warnings = analyse(container, uid, history)
    assert warnings == [] and fake_llm.requests == [] and report.insights_source == "rules"
    bfs = report.topic("bfs")
    assert (bfs.topic_name, bfs.questions, bfs.correct, bfs.accuracy, bfs.status) == ("BFS", 10, 4, 0.4, "weak")
    assert report.topic("dynamic-programming").questions == 0
    kinds = [(i.kind, i.topic_id) for i in report.insights]
    assert kinds == [("weakness", "bfs"), ("coverage_gap", "dynamic-programming")]
    assert "40% correct over 10 questions" in report.insights[0].text
    assert container.performance_agent.latest(uid, str(history.id)) == report


def test_rule_insights_always_pass_the_ai_checks(container: AppContainer, uid: str, indexed_course: Course) -> None:
    quiz = ObjectId()
    add_attempt(container, uid, indexed_course, [("bfs", 5, 5), ("dynamic-programming", 0, 3)], minutes=1, quiz_id=quiz)
    for m, c in enumerate([5, 5, 5], start=2):
        add_attempt(container, uid, indexed_course, [("bfs", c, 5), ("dynamic-programming", 3 - m % 3, 3)], minutes=m)
    report, _ = analyse(container, uid, indexed_course)
    by_id = {t.topic_id: t for t in report.topics}
    insights = rule_insights(report.topics)
    assert insights
    for insight in insights:
        draft = InsightDraft(kind=insight.kind, topic_id=insight.topic_id, text=insight.text,
                             evidence={k: float(v) for k, v in insight.evidence.items()})
        assert check_insight(draft, by_id, report.overall)[1] == "ok", insight


def test_ai_insights_are_checked_and_stored_with_computed_values(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                                 history: Course) -> None:
    fake_llm.queue(InsightsDraft(insights=[
        InsightDraft(kind="weakness", topic_id="BFS", text="You got 40% on BFS. Re-read the queue section.",
                     evidence={"accuracy": 0.40, "questions": 10}),
        InsightDraft(kind="coverage_gap", topic_id="dynamic-programming", text="Try a quiz on DP.",
                     evidence={"questions": 0}),
    ]))
    report, warnings = analyse(container, uid, history, insights=True)
    assert warnings == [] and report.insights_source == "ai" and len(report.insights) == 2
    assert report.insights[0].topic_id == "bfs" and report.insights[0].evidence == {"accuracy": 0.4, "questions": 10}
    prompt = fake_llm.requests[0].messages[0].content
    assert "topic_id=bfs; name=BFS; status=weak" in prompt and "accuracy=0.4," in prompt
    assert "queue" not in prompt.lower() and "<source" not in prompt  # only statistics, never document text
    assert container.performance_agent.latest(uid, str(history.id)).insights_source == "ai"


@pytest.mark.parametrize("bad", [
    InsightDraft(kind="weakness", topic_id="graphs", text="x", evidence={"accuracy": 0.4}),              # no topic
    InsightDraft(kind="weakness", topic_id="bfs", text="x", evidence={"accuracy": 0.8}),                 # wrong value
    InsightDraft(kind="weakness", topic_id="bfs", text="x", evidence={"mastery": 0.4}),                  # no metric
    InsightDraft(kind="strength", topic_id="bfs", text="x", evidence={"accuracy": 0.4}),                 # not strong
    InsightDraft(kind="weakness", topic_id="bfs", text="Only 25% right.", evidence={"accuracy": 0.4}),   # made-up %
    InsightDraft(kind="weakness", topic_id="bfs", text="Weak topic.", evidence={}),                      # no evidence
    InsightDraft(kind="weakness", topic_id=None, text="x", evidence={"accuracy": 0.4}),                  # needs topic
    InsightDraft(kind="coverage_gap", topic_id="bfs", text="x", evidence={"questions": 10}),             # has questions
])
def test_ai_insights_that_dont_match_are_rejected(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                                  history: Course, bad: InsightDraft) -> None:
    fake_llm.queue(InsightsDraft(insights=[bad]))
    report, warnings = analyse(container, uid, history, insights=True)
    assert warnings == [NO_VALID_AI_INSIGHTS] and report.insights_source == "rules"
    assert report.insights[0].kind == "weakness" and "40%" in report.insights[0].text


def test_no_llm_call_without_any_questions(container: AppContainer, fake_llm: FakeLLM, uid: str,
                                           indexed_course: Course) -> None:
    report, warnings = analyse(container, uid, indexed_course, insights=True)
    assert fake_llm.requests == [] and report.overall.attempts == 0 and warnings == []


def test_staleness(container: AppContainer, uid: str, history: Course) -> None:
    agent = container.performance_agent
    report, _ = analyse(container, uid, history)
    assert agent.is_current(uid, str(history.id), report)
    add_attempt(container, uid, history, [("bfs", 5, 5)], minutes=10)
    assert not agent.is_current(uid, str(history.id), report)
    report, _ = analyse(container, uid, history)
    container.courses.update(uid, str(history.id), CourseInput(name="Algorithms", topics=[
        TopicInput(name="BFS"), TopicInput(name="Dynamic programming"), TopicInput(name="Heaps")]))
    assert not agent.is_current(uid, str(history.id), report)


def test_summary_is_reproducible_from_the_attempts_it_names(container: AppContainer, uid: str, history: Course) -> None:
    analyse(container, uid, history)
    add_attempt(container, uid, history, [("bfs", 1, 5)], minutes=20)  # after the summary: must not matter
    assert container.performance_agent.verify(uid, str(history.id))
    summary = container.repos.performance.latest(uid, str(history.id))
    container.db["performance_summaries"].update_one({"_id": summary.id}, {"$set": {"topics.0.correct": 9}})
    assert not container.performance_agent.verify(uid, str(history.id))  # a tampered snapshot is detected


def test_another_student_cannot_read_the_report(container: AppContainer, uid: str, history: Course) -> None:
    from app.core.errors import NotFoundError

    analyse(container, uid, history)
    with pytest.raises(NotFoundError):
        container.performance_agent.latest(str(ObjectId()), str(history.id))