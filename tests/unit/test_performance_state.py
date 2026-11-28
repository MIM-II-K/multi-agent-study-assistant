"""The deterministic statistics core, checked against hand-computed values."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from bson import ObjectId

from app.agents import performance_stats as stats
from app.models.attempt import QuestionResponse, QuizAttempt, Score, TopicScore
from app.models.course import Topic

T0 = datetime(2026, 11, 1, 9, 0, tzinfo=UTC)
USER, COURSE = ObjectId(), ObjectId()
TOPICS = [Topic(topic_id="bfs", name="BFS"), Topic(topic_id="dp", name="DP"), Topic(topic_id="graphs", name="Graphs")]


def attempt(quiz_id: ObjectId, day: int, scores: list[tuple[str, int, int]], attempt_no: int = 1) -> QuizAttempt:
    responses = []
    for topic, correct, total in scores:
        for i in range(total):
            right = i < correct
            responses.append(QuestionResponse(question_id=f"q{len(responses) + 1}", topic_id=topic, difficulty="medium",
                                              selected_key="A" if right else "B", correct_key="A", is_correct=right))
    n_correct = sum(r.is_correct for r in responses)
    percent = round(100 * n_correct / len(responses), 1)
    at = T0 + timedelta(days=day)
    return QuizAttempt(user_id=USER, course_id=COURSE, quiz_id=quiz_id, attempt_no=attempt_no, started_at=at,
                       submitted_at=at, responses=responses,
                       score=Score(correct=n_correct, total=len(responses), percent=percent),
                       by_topic=[TopicScore(topic_id=t, correct=c, total=n) for t, c, n in scores])


@pytest.mark.parametrize("correct, total, expected", [(8, 10, 0.4902), (10, 10, 0.7225), (15, 15, 0.7961),
                                                      (0, 5, 0.0), (4, 6, 0.3000)])
def test_wilson_lower_bound(correct: int, total: int, expected: float) -> None:
    assert stats.wilson_lower_bound(correct, total) == pytest.approx(expected, abs=1e-3)


def test_wilson_with_no_questions() -> None:
    assert stats.wilson_lower_bound(0, 0) is None


@pytest.mark.parametrize("values, trend", [
    ([0.2, 0.5, 0.8], "improving"),     # slope +0.3
    ([1.0, 0.5, 0.0], "declining"),     # slope -0.5
    ([0.8, 0.8, 0.7], "stable"),        # slope -0.05: not beyond the threshold
    ([0.5, 0.9], "insufficient_data"),  # fewer than 3 attempts
])
def test_trend(values: list[float], trend: str) -> None:
    assert stats.classify_trend(values) == trend


@pytest.mark.parametrize("correct, total, status", [
    (4, 4, "insufficient_data"),   # fewer than 5 questions, however good
    (2, 6, "weak"),                # lower bound 0.10
    (10, 10, "developing"),        # lower bound 0.72: perfect, but 10 questions isn't enough for "strong"
    (15, 15, "strong"),            # lower bound 0.80
])
def test_status(correct: int, total: int, status: str) -> None:
    assert stats.classify_status(total, stats.wilson_lower_bound(correct, total)) == status


def test_hand_checked_history() -> None:
    quiz_a, quiz_b, quiz_c = ObjectId(), ObjectId(), ObjectId()
    attempts = [
        attempt(quiz_a, 1, [("bfs", 2, 3), ("dp", 0, 2)]),
        attempt(quiz_a, 2, [("bfs", 3, 3), ("dp", 2, 2)], attempt_no=2),   # retake: practice only
        attempt(quiz_b, 3, [("bfs", 1, 2)]),
        attempt(quiz_c, 4, [("bfs", 1, 1), ("removed-topic", 1, 1)]),      # a topic no longer in the course
    ]
    result = stats.compute(TOPICS, attempts)
    bfs, dp, graphs = result.topics

    # BFS counts quiz A (first attempt) 2/3, quiz B 1/2, quiz C 1/1: 4 of 6.
    assert (bfs.questions, bfs.correct, bfs.accuracy, bfs.recent_accuracy) == (6, 4, 0.6667, 0.6667)
    assert bfs.lower_bound == pytest.approx(0.3000, abs=1e-3)
    assert bfs.status == "weak"          # lower bound under 0.5
    assert bfs.trend == "improving"      # per attempt 0.667, 0.5, 1.0: slope +0.167
    assert bfs.last_practised_at == T0 + timedelta(days=4)

    # DP: only the first attempt (0/2) counts; the 2/2 retake updates "last practised" only.
    assert (dp.questions, dp.correct, dp.accuracy, dp.status, dp.trend) == (2, 0, 0.0, "insufficient_data",
                                                                            "insufficient_data")
    assert dp.last_practised_at == T0 + timedelta(days=2)

    assert (graphs.questions, graphs.accuracy, graphs.lower_bound, graphs.last_practised_at) == (0, None, None, None)

    # Overall, current topics only: quiz A 2/5, quiz B 1/2, quiz C 1/1 -> 4 of 8.
    o = result.overall
    assert (o.attempts, o.questions, o.accuracy, o.recent_accuracy) == (3, 8, 0.5, 0.5)
    assert (result.counted_attempts, result.retakes) == (3, 1)


def test_recent_accuracy_uses_the_last_three_counted_attempts() -> None:
    attempts = [attempt(ObjectId(), day, [("bfs", c, 2)]) for day, c in enumerate([0, 0, 2, 2, 2])]
    bfs = stats.compute(TOPICS, attempts).topics[0]
    assert bfs.accuracy == 0.6 and bfs.recent_accuracy == 1.0


def test_skipped_questions_count_as_wrong() -> None:
    a = attempt(ObjectId(), 1, [("bfs", 1, 2)])
    skipped = a.model_copy(update={"responses": [a.responses[0], a.responses[1].model_copy(
        update={"selected_key": None})]})
    assert stats.compute(TOPICS, [skipped]).topics[0].accuracy == 0.5


def test_deterministic() -> None:
    attempts = [attempt(ObjectId(), d, [("bfs", d % 3, 3), ("dp", 1, 2)]) for d in range(6)]
    assert stats.compute(TOPICS, attempts) == stats.compute(TOPICS, list(attempts))


def test_no_attempts() -> None:
    result = stats.compute(TOPICS, [])
    assert result.overall.attempts == 0 and result.overall.accuracy is None
    assert [t.status for t in result.topics] == ["insufficient_data"] * 3