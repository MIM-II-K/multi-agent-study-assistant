"""Performance Analysis Agent: statistics in code, insights phrased by the LLM and checked against them.

- Every number comes from `performance_stats.compute` (deterministic; see that module for the rules).
- Insights are written by rules in code by default, at no cost. When asked, the LLM rewrites them from the
  computed statistics only. Each LLM insight is checked: its topic must exist, its evidence must name real
  metrics with the exact computed values, its kind must match the topic's status or trend, and any
  percentage in its text must be one of its evidence values. Insights that fail are dropped; if none
  survive, the rule-based insights are kept and a warning says so.
- Each analysis is saved as an insert-only snapshot naming the last attempt it covered, so it can be
  re-checked later (`verify`).
"""

from __future__ import annotations

import logging
import re

from app.agents import performance_stats as stats
from app.agents.prompts import performance as prompts
from app.core.clock import Clock
from app.llm.base import ChatMessage, LLMClient, LLMRequest
from app.llm.structured import complete_structured
from app.models.attempt import QuizAttempt
from app.models.course import Course, Topic
from app.models.performance import InsightRecord, PerformanceSummary, SummarySource
from app.repositories.analytics import PerformanceSummaryRepository
from app.repositories.courses import CourseRepository
from app.repositories.quizzes import QuizAttemptRepository
from app.schemas.performance import (
    Insight,
    InsightDraft,
    InsightsDraft,
    OverallPerformance,
    PerformanceReport,
    PerformanceRequest,
    TopicPerformance,
)

logger = logging.getLogger(__name__)

MAX_INSIGHTS = 5
FLOAT_TOLERANCE = 0.0051          # evidence values may be rounded to 2 decimals
_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%")
_TOPIC_METRICS = ("questions", "correct", "accuracy", "lower_bound", "recent_accuracy")
_COURSE_METRICS = ("attempts", "questions", "accuracy", "recent_accuracy")
NO_VALID_AI_INSIGHTS = "The AI-written insights didn't match your statistics, so the standard insights are shown."


def _pct(value: float) -> str:
    return f"{round(value * 100)}%"


class PerformanceAgent:
    name = "performance"

    def __init__(self, *, attempts: QuizAttemptRepository, summaries: PerformanceSummaryRepository,
                 courses: CourseRepository, llm: LLMClient, clock: Clock) -> None:
        self._attempts = attempts
        self._summaries = summaries
        self._courses = courses
        self._llm = llm
        self._clock = clock

    # == analysis ================================================================================
    def analyse(self, request: PerformanceRequest) -> tuple[PerformanceReport, list[str]]:
        """Compute, phrase, save. Returns the report and any warnings. LLM errors propagate (the graph
        retries transient ones and then falls back to `generate_insights=False`)."""
        course = self._courses.get(request.user_id, request.course_id)
        attempts = self._attempts.list_for_course(request.user_id, request.course_id)  # oldest first
        computed = stats.compute(course.topics, attempts)
        topics = _topic_performance(computed, course.topics)
        overall = OverallPerformance(attempts=computed.overall.attempts, retakes=computed.retakes,
                                     questions=computed.overall.questions, accuracy=computed.overall.accuracy,
                                     recent_accuracy=computed.overall.recent_accuracy)
        warnings: list[str] = []
        insights, source = rule_insights(topics), "rules"
        if request.generate_insights and overall.questions > 0:
            written = self._llm_insights(overall, topics)
            if written:
                insights, source = written, "ai"
            else:
                warnings.append(NO_VALID_AI_INSIGHTS)

        last = attempts[-1] if attempts else None
        summary = PerformanceSummary(
            user_id=course.user_id, course_id=course.id, algorithm_version=stats.ALGORITHM_VERSION,
            computed_at=self._clock.now(),
            source=SummarySource(attempt_count=len(attempts), last_attempt_id=last.id if last else None,
                                 last_submitted_at=last.submitted_at if last else None),
            overall=computed.overall, topics=computed.topics,
            insights=[InsightRecord(**i.model_dump()) for i in insights], insights_source=source)
        self._summaries.insert(summary)
        return self._report(summary, course, retakes=computed.retakes), warnings

    def latest(self, user_id: str, course_id: str) -> PerformanceReport | None:
        course = self._courses.get(user_id, course_id)
        summary = self._summaries.latest(user_id, course_id)
        if summary is None:
            return None
        retakes = stats.compute(_topics_of(summary), self._covered(user_id, course_id, summary)).retakes
        return self._report(summary, course, retakes=retakes)

    def is_current(self, user_id: str, course_id: str, report: PerformanceReport) -> bool:
        """Still valid: no newer attempt, and the course's topics haven't changed since."""
        course = self._courses.get(user_id, course_id)
        attempts = self._attempts.list_for_course(user_id, course_id, newest_first=True)
        newest = str(attempts[0].id) if attempts else None
        return newest == report.last_attempt_id and [t.topic_id for t in course.topics] == \
            [t.topic_id for t in report.topics]

    def verify(self, user_id: str, course_id: str) -> bool:
        """Re-run the statistics on exactly the attempts the latest summary covered and compare."""
        summary = self._summaries.latest(user_id, course_id)
        if summary is None:
            return True
        computed = stats.compute(_topics_of(summary), self._covered(user_id, course_id, summary))
        return computed.overall == summary.overall and computed.topics == summary.topics

    def _covered(self, user_id: str, course_id: str, summary: PerformanceSummary) -> list[QuizAttempt]:
        attempts = self._attempts.list_for_course(user_id, course_id)
        if summary.source.last_attempt_id is None:
            return []
        ids = [a.id for a in attempts]
        return attempts[:ids.index(summary.source.last_attempt_id) + 1] \
            if summary.source.last_attempt_id in ids else attempts

    # == insights ================================================================================
    def _llm_insights(self, overall: OverallPerformance, topics: list[TopicPerformance]) -> list[Insight]:
        request = LLMRequest(system=prompts.SYSTEM,
                             messages=[ChatMessage(role="user", content=prompts.build_user_message(overall, topics))],
                             temperature=0.3, max_tokens=1500, purpose="performance.insights")
        draft, _ = complete_structured(self._llm, request, InsightsDraft)
        by_id = {t.topic_id: t for t in topics}
        accepted: list[Insight] = []
        rejected: dict[str, int] = {}
        for item in draft.insights:
            insight, reason = check_insight(item, by_id, overall)
            if insight is None:
                rejected[reason] = rejected.get(reason, 0) + 1
            elif len(accepted) < MAX_INSIGHTS:
                accepted.append(insight)
        if rejected:
            logger.info("llm insights rejected", extra={"reasons": rejected})
        return accepted

    def _report(self, summary: PerformanceSummary, course: Course, *, retakes: int) -> PerformanceReport:
        names = {t.topic_id: t.name for t in course.topics}
        topics = [TopicPerformance(topic_name=names.get(t.topic_id, t.topic_id), **t.model_dump())
                  for t in summary.topics]
        o = summary.overall
        return PerformanceReport(
            summary_id=str(summary.id), course_id=str(summary.course_id), computed_at=summary.computed_at,
            algorithm_version=summary.algorithm_version,
            overall=OverallPerformance(attempts=o.attempts, retakes=retakes, questions=o.questions,
                                       accuracy=o.accuracy, recent_accuracy=o.recent_accuracy),
            topics=topics, insights=[Insight(**i.model_dump()) for i in summary.insights],
            insights_source=summary.insights_source,
            last_attempt_id=str(summary.source.last_attempt_id) if summary.source.last_attempt_id else None)


# == helpers =====================================================================================
def _topic_performance(computed: stats.Computed, topics: list[Topic]) -> list[TopicPerformance]:
    names = {t.topic_id: t.name for t in topics}
    return [TopicPerformance(topic_name=names[t.topic_id], **t.model_dump()) for t in computed.topics]


def _topics_of(summary: PerformanceSummary) -> list[Topic]:
    """The topic list a summary was computed with (names don't affect the statistics)."""
    return [Topic(topic_id=t.topic_id, name=t.topic_id) for t in summary.topics]


def _metrics(topic: TopicPerformance | None, overall: OverallPerformance) -> dict[str, float | int]:
    source = topic if topic is not None else overall
    names = _TOPIC_METRICS if topic is not None else _COURSE_METRICS
    return {name: getattr(source, name) for name in names if getattr(source, name) is not None}


def check_insight(item: InsightDraft, topics: dict[str, TopicPerformance],
                  overall: OverallPerformance) -> tuple[Insight | None, str]:
    """Accept an LLM-written insight only if everything it claims matches the computed statistics."""
    text = " ".join(item.text.split())
    if not 1 <= len(text) <= 600:
        return None, "bad_text"
    topic_id = (item.topic_id or "").strip().lower() or None
    topic = topics.get(topic_id) if topic_id else None
    if topic_id and topic is None:
        return None, "unknown_topic"
    if topic is None and item.kind != "practice_more":
        return None, "kind_needs_topic"
    expected_kind = {
        "weakness": topic is not None and topic.status == "weak",
        "strength": topic is not None and topic.status == "strong",
        "improvement": topic is not None and topic.trend == "improving",
        "decline": topic is not None and topic.trend == "declining",
        "coverage_gap": topic is not None and topic.questions == 0,
        "practice_more": topic is None or topic.status in ("insufficient_data", "developing"),
    }[item.kind]
    if not expected_kind:
        return None, "kind_mismatch"

    metrics = _metrics(topic, overall)
    if not item.evidence:
        return None, "no_evidence"
    evidence: dict[str, float | int] = {}
    for name, value in item.evidence.items():
        if name not in metrics:
            return None, "unknown_metric"
        actual = metrics[name]
        tolerance = 1e-9 if isinstance(actual, int) else FLOAT_TOLERANCE
        if abs(float(value) - float(actual)) > tolerance:
            return None, "wrong_value"
        evidence[name] = actual  # store the computed value, not the model's copy
    fractions = [v for v in evidence.values() if isinstance(v, float)]
    for percent in _PERCENT.findall(text):
        if not any(abs(float(percent) - v * 100) <= 1.0 for v in fractions):
            return None, "unsupported_percentage"
    return Insight(kind=item.kind, topic_id=topic.topic_id if topic else None, text=text, evidence=evidence), "ok"


def rule_insights(topics: list[TopicPerformance]) -> list[Insight]:
    """Plain, always-correct insights written by code (used by default and as the LLM fallback)."""
    out: list[Insight] = []
    weak = sorted((t for t in topics if t.status == "weak"), key=lambda t: t.lower_bound or 0)
    for t in weak[:2]:
        out.append(Insight(kind="weakness", topic_id=t.topic_id, evidence={
            "accuracy": t.accuracy, "questions": t.questions, "lower_bound": t.lower_bound},
            text=f"{t.topic_name} is one of your weakest areas: {_pct(t.accuracy)} correct over {t.questions} "
                 "questions. Re-read your notes on it, then take a short quiz on just this topic."))
    for t in (t for t in topics if t.trend == "declining" and t.recent_accuracy is not None):
        out.append(Insight(kind="decline", topic_id=t.topic_id,
                           evidence={"recent_accuracy": t.recent_accuracy, "accuracy": t.accuracy},
                           text=f"Your recent results on {t.topic_name} have slipped to {_pct(t.recent_accuracy)}, "
                                f"against {_pct(t.accuracy)} overall. Review your recent mistakes on it."))
    for t in [t for t in topics if t.questions == 0][:2]:
        out.append(Insight(kind="coverage_gap", topic_id=t.topic_id, evidence={"questions": 0},
                           text=f"You haven't been quizzed on {t.topic_name} yet. Include it in your next quiz to "
                                "see where you stand."))
    for t in [t for t in topics if 0 < t.questions < stats.MIN_QUESTIONS][:2]:
        plural = "s" if t.questions != 1 else ""
        out.append(Insight(kind="practice_more", topic_id=t.topic_id, evidence={"questions": t.questions},
                           text=f"Only {t.questions} question{plural} on {t.topic_name} so far. A few more will "
                                "show how well you know it."))
    for t in (t for t in topics if t.trend == "improving" and t.recent_accuracy is not None):
        out.append(Insight(kind="improvement", topic_id=t.topic_id, evidence={"recent_accuracy": t.recent_accuracy},
                           text=f"{t.topic_name} is improving: {_pct(t.recent_accuracy)} in your recent quizzes. "
                                "Keep it going with a mixed-difficulty quiz."))
    for t in sorted((t for t in topics if t.status == "strong"), key=lambda t: -(t.lower_bound or 0))[:2]:
        out.append(Insight(kind="strength", topic_id=t.topic_id,
                           evidence={"accuracy": t.accuracy, "questions": t.questions},
                           text=f"{t.topic_name} looks solid: {_pct(t.accuracy)} correct over {t.questions} "
                                "questions. A hard quiz now and then will keep it fresh."))
    return out[:MAX_INSIGHTS]