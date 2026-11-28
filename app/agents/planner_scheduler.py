"""The Study Planner's scheduler, in code. No LLM: it decides what is studied when and for how long.

1. Each topic gets a priority score from how weak it is (1 − the Wilson lower bound, plus a bonus for a
   weak status; untested topics count as moderately weak, so proven weaknesses come first), its trend,
   and how long since it was practised.
2. Study days are the chosen weekdays from the start date to the end date, never past the exam date.
3. Each day, spaced reviews due that day are booked first (15 minutes each). The rest of the day's budget
   is split into sessions (30 minutes, longer when the daily budget is large, so a day stays a handful
   of items). Each session goes to the topic furthest below its share of the time (its score divided by
   the sum of scores), with one session per topic per day unless a topic is a whole session behind.
4. The activity follows the topic's state: untested topics start with reading, weak topics cycle through
   reading, reviewing mistakes and quizzes, strong topics get short quizzes. The last two study days
   before an exam are quizzes.
5. When a weak or untested topic is first studied, short spaced reviews are booked 1, 3 and 7 days later
   (on the next study day on or after each).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from app.models.study_plan import ActivityType, Priority
from app.schemas.performance import TopicPerformance

SESSION_MINUTES = 30
MAX_SESSION_MINUTES = 90
REVIEW_MINUTES = 15
MIN_SESSION = 10
REVIEW_OFFSETS = (1, 3, 7)
FINAL_QUIZ_DAYS = 2
UNTESTED_WEAKNESS = 0.5
WEAK_BONUS = 0.2

_CYCLES: dict[str, tuple[ActivityType, ...]] = {
    "untested": ("read", "quiz", "summarise"),
    "weak": ("read", "review_mistakes", "quiz"),
    "declining": ("review_mistakes", "quiz"),
    "developing": ("quiz", "summarise"),
    "strong": ("quiz",),
}


@dataclass(frozen=True)
class Slot:
    date: date
    topic_id: str
    activity_type: ActivityType
    minutes: int
    priority: Priority
    session: int          # 0-based count of this topic's main sessions (used to rotate resources)


@dataclass
class _State:
    allocated: dict[str, int] = field(default_factory=dict)
    sessions: dict[str, int] = field(default_factory=dict)
    reviews: dict[date, list[str]] = field(default_factory=dict)
    reviewed_from: set[str] = field(default_factory=set)


def kind_of(topic: TopicPerformance) -> str:
    if topic.questions == 0:
        return "untested"
    if topic.status == "weak":
        return "weak"
    if topic.trend == "declining":
        return "declining"
    if topic.status == "strong":
        return "strong"
    return "developing"


def priority_of(topic: TopicPerformance) -> Priority:
    kind = kind_of(topic)
    if kind in ("weak", "declining", "untested"):
        return "high"
    return "low" if kind == "strong" else "medium"


def score(topic: TopicPerformance, today: date) -> float:
    weakness = UNTESTED_WEAKNESS if topic.lower_bound is None else 1.0 - topic.lower_bound
    if topic.status == "weak":
        weakness += WEAK_BONUS
    trend = {"declining": 0.3, "improving": -0.1}.get(topic.trend, 0.0)
    if topic.last_practised_at is None:
        recency = 0.3
    else:
        days = (today - _as_date(topic.last_practised_at)).days
        recency = 0.3 * min(max(days, 0) / 14, 1.0)
    return max(0.1, round(weakness + trend + recency, 6))


def _as_date(value: datetime | date) -> date:
    return value.date() if isinstance(value, datetime) else value


def session_minutes(minutes_per_day: int, topic_count: int) -> int:
    """30 minutes, or longer when a day's budget would otherwise mean many sessions per topic."""
    per_topic = minutes_per_day // max(1, min(topic_count, 4))
    return max(SESSION_MINUTES, min(MAX_SESSION_MINUTES, per_topic))


def study_days(start: date, end: date, weekdays: list[int], exam_date: date | None) -> list[date]:
    last = min(end, exam_date) if exam_date and exam_date >= start else end
    return [start + timedelta(days=i) for i in range((last - start).days + 1)
            if (start + timedelta(days=i)).weekday() in weekdays]


def schedule(topics: list[TopicPerformance], days: list[date], minutes_per_day: int, today: date, *,
             exam_date: date | None = None, booked: dict[date, int] | None = None,
             past_sessions: dict[str, int] | None = None) -> list[Slot]:
    """Slots for `days`. `booked` holds minutes already taken by kept items; `past_sessions` counts each
    topic's kept main sessions so activities continue their cycle after an update."""
    if not topics or not days:
        return []
    booked = booked or {}
    state = _State(sessions=dict(past_sessions or {}))
    scores = {t.topic_id: score(t, today) for t in topics}
    total_score = sum(scores.values())
    by_id = {t.topic_id: t for t in topics}
    final_days = set(days[-FINAL_QUIZ_DAYS:]) if exam_date and days and days[-1] == exam_date else set()
    session_length = session_minutes(minutes_per_day, len(topics))
    slots: list[Slot] = []

    for day in days:
        budget = minutes_per_day - booked.get(day, 0)
        used: set[str] = set()
        for topic_id in state.reviews.pop(day, []):
            if budget < 5 or topic_id in used:
                continue
            minutes = min(REVIEW_MINUTES, budget)
            slots.append(Slot(day, topic_id, "spaced_review", minutes, priority_of(by_id[topic_id]), -1))
            state.allocated[topic_id] = state.allocated.get(topic_id, 0) + minutes
            used.add(topic_id)
            budget -= minutes

        while budget >= MIN_SESSION:
            minutes = min(session_length, budget)
            if budget - minutes < MIN_SESSION:
                minutes = budget  # absorb a remainder too small for its own session
            spent = sum(state.allocated.values()) + minutes

            def deficit(t: TopicPerformance, spent: int = spent) -> float:
                return scores[t.topic_id] / total_score * spent - state.allocated.get(t.topic_id, 0)

            # One session per topic per day, unless a topic is a whole session behind its share (for example
            # a weak topic whose spaced review already took its place today).
            candidates = [t for t in topics if t.topic_id not in used or deficit(t) >= minutes] or topics
            pick = max(candidates, key=lambda t: (deficit(t), scores[t.topic_id]))
            topic_id = pick.topic_id
            kind = kind_of(pick)
            session = state.sessions.get(topic_id, 0)
            activity: ActivityType = "quiz" if day in final_days else _CYCLES[kind][session % len(_CYCLES[kind])]
            slots.append(Slot(day, topic_id, activity, minutes, priority_of(pick), session))
            state.allocated[topic_id] = state.allocated.get(topic_id, 0) + minutes
            state.sessions[topic_id] = session + 1
            used.add(topic_id)
            budget -= minutes
            if kind in ("weak", "untested") and topic_id not in state.reviewed_from and activity != "quiz":
                state.reviewed_from.add(topic_id)
                for offset in REVIEW_OFFSETS:
                    target = next((d for d in days if d >= day + timedelta(days=offset)), None)
                    if target is not None and target not in final_days:
                        state.reviews.setdefault(target, []).append(topic_id)
    return slots