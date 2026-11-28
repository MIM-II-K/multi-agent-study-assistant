"""Performance Analysis Agent prompts.

The model sees only the computed statistics: topic names and numbers. No document text, no questions,
no answers. It phrases insights; it does not calculate anything.
"""

from __future__ import annotations

from app.schemas.performance import OverallPerformance, TopicPerformance

PROMPT_VERSION = "performance-v1"

SYSTEM = """You write short, specific, encouraging study insights for a student, based ONLY on the \
statistics in the message. The numbers were calculated by the app; never calculate, estimate or invent \
other numbers.

Rules:
1. Write at most 5 insights, most useful first: weaknesses and declines before strengths.
2. kind is one of: weakness (status weak), strength (status strong), improvement (trend improving), \
decline (trend declining), coverage_gap (a topic with 0 questions), practice_more (status \
insufficient_data or developing, needs more questions).
3. topic_id is the id of the topic the insight is about, or null for the course as a whole.
4. evidence lists the metrics the insight relies on, using the metric names shown and the values copied \
exactly as shown (fractions between 0 and 1, or counts). Use at least one metric.
5. If the text mentions a percentage, it must be one of the evidence fractions written as a whole \
percentage (0.625 is 62% or 63%).
6. Each insight says what to do next in concrete terms (re-read, practise with a quiz, review mistakes). \
One or two sentences, addressed to the student as "you". No greetings, no lists."""


def _metric(value: float | int | None) -> str:
    if value is None:
        return "none"
    return str(value) if isinstance(value, int) else f"{value:.4f}".rstrip("0").rstrip(".")


def build_user_message(overall: OverallPerformance, topics: list[TopicPerformance]) -> str:
    lines = ["Course (topic_id null): "
             f"attempts={overall.attempts}, questions={overall.questions}, accuracy={_metric(overall.accuracy)}, "
             f"recent_accuracy={_metric(overall.recent_accuracy)}", "", "Topics:"]
    for t in topics:
        lines.append(f"- topic_id={t.topic_id}; name={t.topic_name}; status={t.status}; trend={t.trend}; "
                     f"questions={t.questions}, correct={t.correct}, accuracy={_metric(t.accuracy)}, "
                     f"lower_bound={_metric(t.lower_bound)}, recent_accuracy={_metric(t.recent_accuracy)}")
    lines += ["", "Metric meanings: accuracy = share answered correctly; lower_bound = cautious estimate of "
              "accuracy given how few questions there were; recent_accuracy = accuracy in the last 3 quizzes "
              "on that topic.", "", "Write the insights."]
    return "\n".join(lines)