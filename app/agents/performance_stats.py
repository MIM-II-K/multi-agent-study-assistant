"""Deterministic statistics behind the Performance Analysis Agent. No LLM, no clock, no randomness.

Given a course's topics and its quiz attempts (oldest first), `compute` always returns the same numbers,
so a stored summary can be re-checked against the attempts it names.

Counting rules (ALGORITHM_VERSION "perf-v1"):
- Only the FIRST attempt at each quiz counts towards accuracy, confidence, trend and status. A retake comes
  after the student has seen the answers, so it measures memory of that quiz rather than the topic.
  Retakes still count as practice for `last_practised_at`.
- A skipped question counts as answered wrongly: skipping hard questions must not raise accuracy.
- Only the course's current topics are reported; questions on topics removed from the course are ignored.
- A topic needs MIN_QUESTIONS questions to be classified. It is weak when the Wilson 95% lower bound of
  its accuracy is below WEAK_BELOW, and strong when it is at least STRONG_FROM; otherwise developing.
- The trend is the least-squares slope of the topic's per-attempt accuracy over at least TREND_MIN_ATTEMPTS
  attempts; beyond ±TREND_THRESHOLD per attempt counts as improving or declining.
- Recent accuracy pools the last RECENT_ATTEMPTS counted attempts (that included the topic).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from app.models.attempt import QuizAttempt
from app.models.course import Topic
from app.models.performance import OverallStats, TopicStats, TopicStatus, Trend

ALGORITHM_VERSION = "perf-v1"
MIN_QUESTIONS = 5
WEAK_BELOW = 0.5
STRONG_FROM = 0.75
TREND_MIN_ATTEMPTS = 3
TREND_THRESHOLD = 0.05
RECENT_ATTEMPTS = 3
Z_95 = 1.959964
DECIMALS = 4


def wilson_lower_bound(correct: int, total: int, z: float = Z_95) -> float | None:
    """Lower end of the Wilson score interval: a cautious estimate of the true accuracy."""
    if total <= 0:
        return None
    p = correct / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, (centre - margin) / denominator)


def slope(values: list[float]) -> float:
    """Least-squares slope of values against their index (0, 1, 2, ...)."""
    n = len(values)
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    denominator = sum((i - mean_x) ** 2 for i in range(n))
    if denominator == 0:
        return 0.0
    return sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denominator


def classify_trend(per_attempt_accuracy: list[float]) -> Trend:
    if len(per_attempt_accuracy) < TREND_MIN_ATTEMPTS:
        return "insufficient_data"
    s = round(slope(per_attempt_accuracy), 6)  # so a slope of exactly ±0.05 isn't tipped over by float error
    if s > TREND_THRESHOLD:
        return "improving"
    if s < -TREND_THRESHOLD:
        return "declining"
    return "stable"


def classify_status(questions: int, lower_bound: float | None) -> TopicStatus:
    if questions < MIN_QUESTIONS or lower_bound is None:
        return "insufficient_data"
    if lower_bound < WEAK_BELOW:
        return "weak"
    if lower_bound >= STRONG_FROM:
        return "strong"
    return "developing"


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DECIMALS)


@dataclass
class _Tally:
    correct: int = 0
    total: int = 0
    per_attempt: list[tuple[int, int]] = field(default_factory=list)   # (correct, total) per counted attempt
    last_practised_at: datetime | None = None


@dataclass(frozen=True)
class Computed:
    overall: OverallStats
    topics: list[TopicStats]
    counted_attempts: int
    retakes: int


def counted(attempts: list[QuizAttempt]) -> list[QuizAttempt]:
    """First attempt per quiz, in submission order."""
    seen: set[str] = set()
    first: list[QuizAttempt] = []
    for attempt in attempts:
        key = str(attempt.quiz_id)
        if key not in seen:
            seen.add(key)
            first.append(attempt)
    return first


def compute(topics: list[Topic], attempts: list[QuizAttempt]) -> Computed:
    """`attempts` must be ordered by (submitted_at, _id), oldest first, as the repository returns them."""
    known = {t.topic_id for t in topics}
    tallies = {t.topic_id: _Tally() for t in topics}
    first = counted(attempts)
    first_ids = {a.id for a in first}

    for attempt in attempts:
        for score in attempt.by_topic:
            if score.topic_id in known:
                tallies[score.topic_id].last_practised_at = attempt.submitted_at
        if attempt.id not in first_ids:
            continue
        for score in attempt.by_topic:
            if score.topic_id not in known:
                continue
            tally = tallies[score.topic_id]
            tally.correct += score.correct
            tally.total += score.total
            tally.per_attempt.append((score.correct, score.total))

    topic_stats = []
    for topic in topics:
        t = tallies[topic.topic_id]
        lower = wilson_lower_bound(t.correct, t.total)
        recent = t.per_attempt[-RECENT_ATTEMPTS:]
        recent_total = sum(n for _, n in recent)
        topic_stats.append(TopicStats(
            topic_id=topic.topic_id, questions=t.total, correct=t.correct,
            accuracy=_round(t.correct / t.total) if t.total else None, lower_bound=_round(lower),
            recent_accuracy=_round(sum(c for c, _ in recent) / recent_total) if recent_total else None,
            trend=classify_trend([c / n for c, n in t.per_attempt]), status=classify_status(t.total, lower),
            last_practised_at=t.last_practised_at))

    # Overall figures cover the course's current topics only, so they agree with the topic table.
    per_attempt = [(sum(s.correct for s in a.by_topic if s.topic_id in known),
                    sum(s.total for s in a.by_topic if s.topic_id in known)) for a in first]
    per_attempt = [(c, n) for c, n in per_attempt if n]
    questions = sum(n for _, n in per_attempt)
    recent = per_attempt[-RECENT_ATTEMPTS:]
    recent_total = sum(n for _, n in recent)
    overall = OverallStats(
        attempts=len(per_attempt), questions=questions,
        accuracy=_round(sum(c for c, _ in per_attempt) / questions) if questions else None,
        recent_accuracy=_round(sum(c for c, _ in recent) / recent_total) if recent_total else None)
    return Computed(overall=overall, topics=topic_stats, counted_attempts=len(first),
                    retakes=len(attempts) - len(first))