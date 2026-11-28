"""Study Planner Agent: a dated revision plan from the student's progress, availability and exam date.

- The schedule (which topic, which day, how long, what kind of activity) comes from `planner_scheduler`,
  in code. The rationale explaining the split is also written in code from the same numbers.
- Objectives and activity descriptions are templates by default. When asked, one LLM request rewrites them
  for the fixed slots; each rewrite is checked (known slot, length, and every number in it must be the
  slot's minutes, one of its page numbers, or 5) and failures keep the template.
- Plans are versioned: creating or updating inserts a new version and supersedes the old one. An update
  keeps every item already started, done or skipped, and every past item, unchanged; only upcoming
  untouched items are rescheduled from the latest progress.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import date
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.agents import planner_scheduler as scheduler
from app.agents.prompts import planner as prompts
from app.core.clock import Clock
from app.core.errors import InvalidInputError, NotFoundError
from app.llm.base import ChatMessage, LLMClient, LLMRequest
from app.llm.structured import complete_structured
from app.models.course import Course
from app.models.study_plan import ChangeLogEntry, ItemStatus, PlanBasis, PlanItem, ResourceRef, StudyPlan
from app.repositories.courses import CourseRepository
from app.repositories.documents import ChunkRepository, DocumentRepository
from app.repositories.study_plans import StudyPlanRepository
from app.repositories.users import UserRepository
from app.schemas.performance import PerformanceReport, TopicPerformance
from app.schemas.plan import GeneratePlanPayload, PlanItemView, PlanView, PlanWordingDraft, ResourceView

logger = logging.getLogger(__name__)

MAX_RESOURCES_PER_TOPIC = 3
_NUMBER = re.compile(r"\d+")
_PAGES = {"read", "summarise", "review_mistakes", "spaced_review"}


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{round(value * 100)}%"


class PlannerAgent:
    name = "planner"

    def __init__(self, *, plans: StudyPlanRepository, chunks: ChunkRepository, documents: DocumentRepository,
                 users: UserRepository, courses: CourseRepository, llm: LLMClient, clock: Clock) -> None:
        self._plans = plans
        self._chunks = chunks
        self._documents = documents
        self._users = users
        self._courses = courses
        self._llm = llm
        self._clock = clock

    # == public ==================================================================================
    def today(self, user_id: str) -> date:
        """Today's date where the student is (plans are made of calendar days)."""
        tz = self._users.get(user_id).preferences.timezone
        try:
            return self._clock.now().astimezone(ZoneInfo(tz)).date()
        except ZoneInfoNotFoundError:
            return self._clock.now().date()

    def create(self, user_id: str, course_id: str, payload: GeneratePlanPayload,
               report: PerformanceReport) -> tuple[PlanView, list[str]]:
        user = self._users.get(user_id)
        course = self._courses.get(user_id, course_id)
        if not report.topics:
            raise InvalidInputError("no topics", user_message="Add topics to this course on the Courses page first: "
                                                              "the plan is organised by topic.")
        today = self.today(user_id)
        start = payload.start_date or today
        if start < today:
            raise InvalidInputError("start in the past", user_message="The plan can't start in the past.")
        end = start.fromordinal(start.toordinal() + payload.days - 1)
        minutes = payload.minutes_per_day or user.preferences.max_daily_minutes
        weekdays = payload.study_days or user.preferences.study_days
        days = scheduler.study_days(start, end, weekdays, course.exam_date)
        if not days:
            raise InvalidInputError("no study days", user_message="There are no study days in that period. Choose "
                                    "more days of the week or a longer plan (or check the exam date).")
        slots = scheduler.schedule(report.topics, days, minutes, today, exam_date=course.exam_date)
        resources = self._resources(user_id, course_id, [t.topic_id for t in report.topics])
        items, warnings, source = self._items(slots, report.topics, resources, user_id, payload.ai_wording)

        goals = [g for g in user.learning_goals if g.course_id is None or str(g.course_id) == course_id]
        active = self._plans.get_active(user_id, course_id)
        plan = StudyPlan(
            user_id=user_id, course_id=course.id, version=(active.version + 1) if active else 1,
            based_on=PlanBasis(performance_summary_id=report.summary_id, goal_ids=[g.goal_id for g in goals],
                               minutes_per_day=minutes, study_days=weekdays, start_date=start, end_date=end),
            items=items, rationale=self._rationale(report.topics, slots, course, days, goals),
            wording_source=source, created_at=self._clock.now(),
            change_log=[ChangeLogEntry(at=self._clock.now(), change="plan created",
                                       reason=f"{len(days)} study days, {minutes} minutes a day")])
        saved = self._plans.activate_new_version(plan, self._clock.now())
        return self._view(saved, course, today), warnings

    def update(self, user_id: str, course_id: str, report: PerformanceReport, *, reason: str,
               ai_wording: bool = False) -> tuple[PlanView, list[str]]:
        """Reschedule the upcoming untouched items of the active plan from the latest progress."""
        course = self._courses.get(user_id, course_id)
        plan = self._plans.get_active(user_id, course_id)
        if plan is None:
            raise NotFoundError("no active plan", user_message="There is no study plan for this course yet.")
        today = self.today(user_id)
        if today > plan.based_on.end_date:
            raise InvalidInputError("plan ended", user_message=f"This plan ended on {plan.based_on.end_date}. "
                                                               "Create a new plan to keep going.")
        kept = [i for i in plan.items if i.status != "not_started" or i.date < today]
        replaced = [i for i in plan.items if i not in kept]
        booked: dict[date, int] = defaultdict(int)
        sessions: dict[str, int] = defaultdict(int)
        for item in kept:
            if item.date >= today:
                booked[item.date] += item.estimated_minutes
            if item.activity_type != "spaced_review":
                sessions[item.topic_id] += 1
        days = scheduler.study_days(max(today, plan.based_on.start_date), plan.based_on.end_date,
                                    plan.based_on.study_days, course.exam_date)
        slots = scheduler.schedule(report.topics, days, plan.based_on.minutes_per_day, today,
                                   exam_date=course.exam_date, booked=booked, past_sessions=sessions)
        resources = self._resources(user_id, course_id, [t.topic_id for t in report.topics])
        new_items, warnings, source = self._items(slots, report.topics, resources, user_id, ai_wording)
        summary = self._change_summary(replaced, new_items, kept, report.topics)

        version = plan.model_copy(deep=True, update={
            "id": None, "version": plan.version + 1, "status": "active", "superseded_at": None,
            "items": sorted(kept + new_items, key=lambda i: (i.date, i.activity_type != "spaced_review")),
            "based_on": plan.based_on.model_copy(update={"performance_summary_id": report.summary_id}),
            "rationale": self._rationale(report.topics, slots, course, days, []),
            "change_summary": summary, "created_at": self._clock.now(),
            "wording_source": source if ai_wording else plan.wording_source,
            "change_log": [*plan.change_log, ChangeLogEntry(at=self._clock.now(), change="plan updated",
                                                            reason=reason)]})
        version = StudyPlan.model_validate(version.model_dump(exclude={"id"}))
        saved = self._plans.activate_new_version(version, self._clock.now())
        return self._view(saved, course, today), warnings

    def updatable(self, user_id: str, course_id: str) -> bool:
        """Whether a quiz submission should update the plan: there is an active plan that hasn't ended."""
        plan = self._plans.get_active(user_id, course_id)
        return plan is not None and self.today(user_id) <= plan.based_on.end_date

    def active(self, user_id: str, course_id: str) -> PlanView | None:
        course = self._courses.get(user_id, course_id)
        plan = self._plans.get_active(user_id, course_id)
        return None if plan is None else self._view(plan, course, self.today(user_id))

    def set_item_status(self, user_id: str, course_id: str, plan_id: str, item_id: str,
                        status: ItemStatus) -> PlanView:
        course = self._courses.get(user_id, course_id)
        plan = self._plans.update_item_status(user_id, plan_id, item_id, status, self._clock.now())
        return self._view(plan, course, self.today(user_id))

    # == items ===================================================================================
    def _resources(self, user_id: str, course_id: str, topic_ids: list[str]) -> dict[str, list[ResourceRef]]:
        """Per topic: page ranges of the chunks tagged with it, grouped by document, most material first."""
        pages: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
        wanted = set(topic_ids)
        for chunk in self._chunks.iter_for_course(user_id, course_id):
            for topic_id in wanted.intersection(chunk.topic_ids):
                pages[topic_id][str(chunk.document_id)].update(range(chunk.page_start, chunk.page_end + 1))
        out: dict[str, list[ResourceRef]] = {}
        for topic_id, by_doc in pages.items():
            ranges: list[tuple[int, ResourceRef]] = []
            for document_id, page_set in by_doc.items():
                ordered = sorted(page_set)
                start = prev = ordered[0]
                for page in [*ordered[1:], None]:
                    if page is not None and page == prev + 1:
                        prev = page
                        continue
                    ranges.append((prev - start + 1, ResourceRef(document_id=document_id, page_start=start,
                                                                 page_end=prev)))
                    if page is not None:
                        start = prev = page
            ranges.sort(key=lambda r: -r[0])
            out[topic_id] = [r for _, r in ranges[:MAX_RESOURCES_PER_TOPIC]]
        return out

    def _items(self, slots: list[scheduler.Slot], topics: list[TopicPerformance],
               resources: dict[str, list[ResourceRef]], user_id: str,
               ai_wording: bool) -> tuple[list[PlanItem], list[str], str]:
        names = {t.topic_id: t.topic_name for t in topics}
        doc_names = {str(d.id): d.original_filename for d in self._documents.get_many(
            user_id, list({str(r.document_id) for refs in resources.values() for r in refs})).values()}
        items: list[PlanItem] = []
        for slot in slots:
            refs = resources.get(slot.topic_id, [])
            chosen = [refs[max(slot.session, 0) % len(refs)]] if refs and slot.activity_type in _PAGES else []
            objective, activity = _template(slot, names[slot.topic_id], chosen, doc_names)
            items.append(PlanItem(date=slot.date, topic_id=slot.topic_id, learning_objective=objective,
                                  activity_type=slot.activity_type, activity=activity,
                                  estimated_minutes=slot.minutes, priority=slot.priority, resources=chosen))
        warnings: list[str] = []
        source = "rules"
        if ai_wording and items:
            accepted = self._ai_wording(items, names, doc_names)
            if accepted:
                source = "ai"
            else:
                warnings.append("The AI-written activities didn't pass the checks, so the standard wording is used.")
        return items, warnings, source

    def _ai_wording(self, items: list[PlanItem], names: dict[str, str], doc_names: dict[str, str]) -> int:
        """Rewrite objectives and activities in place. Errors propagate so the graph can retry/fall back."""
        slots = [{"slot_id": f"s{n}", "date": i.date.isoformat(), "topic": names[i.topic_id],
                  "type": i.activity_type, "minutes": str(i.estimated_minutes),
                  "reading": "; ".join(_resource_label(r, doc_names) for r in i.resources)}
                 for n, i in enumerate(items, start=1)]
        request = LLMRequest(system=prompts.SYSTEM,
                             messages=[ChatMessage(role="user", content=prompts.build_user_message(slots))],
                             temperature=0.4, max_tokens=min(8000, 800 + 90 * len(items)), purpose="planner.wording")
        draft, _ = complete_structured(self._llm, request, PlanWordingDraft)
        by_slot = {f"s{n}": i for n, i in enumerate(items, start=1)}
        accepted = 0
        for wording in draft.slots:
            item = by_slot.get(wording.slot_id.strip())
            if item is None:
                continue
            objective = " ".join(wording.learning_objective.split())
            activity = " ".join(wording.activity.split())
            if not (3 <= len(objective) <= 400 and 3 <= len(activity) <= 600):
                continue
            allowed = {str(item.estimated_minutes), "5"} | {str(p) for r in item.resources
                                                            for p in range(r.page_start, r.page_end + 1)}
            if any(n not in allowed for n in _NUMBER.findall(objective + " " + activity)):
                continue
            item.learning_objective, item.activity = objective, activity
            accepted += 1
        return accepted

    # == explanations ============================================================================
    @staticmethod
    def _rationale(topics: list[TopicPerformance], slots: list[scheduler.Slot], course: Course,
                   days: list[date], goals: list) -> list[str]:  # noqa: ANN001
        minutes: dict[str, int] = defaultdict(int)
        for slot in slots:
            minutes[slot.topic_id] += slot.minutes
        total = sum(minutes.values()) or 1
        lines = []
        for t in sorted(topics, key=lambda t: -minutes[t.topic_id]):
            kind = scheduler.kind_of(t)
            state = {
                "untested": "not quizzed yet, so it starts with reading",
                "weak": f"weak ({_pct(t.accuracy)} over {t.questions} questions), so it gets more time and "
                        "spaced reviews",
                "declining": f"declining (recently {_pct(t.recent_accuracy)}), so mistakes are reviewed first",
                "strong": f"strong ({_pct(t.accuracy)} over {t.questions} questions), so short quizzes keep it fresh",
                "developing": f"developing ({_pct(t.accuracy)} over {t.questions} questions)",
            }[kind]
            lines.append(f"{t.topic_name}: {state}. {minutes[t.topic_id]} minutes planned "
                         f"({round(100 * minutes[t.topic_id] / total)}% of the time).")
        if any(s.activity_type == "spaced_review" for s in slots):
            lines.append("Weak and new topics come back for short reviews 1, 3 and 7 days after you first study them.")
        if course.exam_date and days and days[-1] == course.exam_date:
            lines.append(f"Your exam is on {course.exam_date.isoformat()}: the plan ends there and the last study "
                         "days are quizzes.")
        for goal in goals:
            when = f" (by {goal.target_date.isoformat()})" if goal.target_date else ""
            lines.append(f"Your goal: {goal.text}{when}.")
        return lines

    @staticmethod
    def _change_summary(replaced: list[PlanItem], new: list[PlanItem], kept: list[PlanItem],
                        topics: list[TopicPerformance]) -> str:
        names = {t.topic_id: t.topic_name for t in topics}
        before: dict[str, int] = defaultdict(int)
        after: dict[str, int] = defaultdict(int)
        for item in replaced:
            before[item.topic_id] += item.estimated_minutes
        for item in new:
            after[item.topic_id] += item.estimated_minutes
        changes = [f"{names.get(t, t)} {before[t]} → {after[t]} min" for t in sorted(set(before) | set(after),
                                                                                       key=lambda t: names.get(t, t))
                   if before[t] != after[t]]
        done = sum(1 for i in kept if i.status in ("done", "in_progress", "skipped"))
        text = f"Rescheduled {len(new)} upcoming sessions from your latest results"
        text += f"; kept {done} you had already started, finished or skipped" if done else ""
        return text + (f". Upcoming time: {', '.join(changes)}." if changes else ". The time per topic is unchanged.")

    # == views ===================================================================================
    def _view(self, plan: StudyPlan, course: Course, today: date) -> PlanView:
        names = {t.topic_id: t.name for t in course.topics}
        doc_ids = list({str(r.document_id) for i in plan.items for r in i.resources})
        doc_names = {str(d.id): d.original_filename for d in self._documents.get_many(str(plan.user_id),
                                                                                       doc_ids).values()}
        items = [PlanItemView(
            item_id=i.item_id, date=i.date, topic_id=i.topic_id, topic_name=names.get(i.topic_id, i.topic_id),
            learning_objective=i.learning_objective, activity_type=i.activity_type, activity=i.activity,
            estimated_minutes=i.estimated_minutes, priority=i.priority, status=i.status, completed_at=i.completed_at,
            resources=[ResourceView(document_id=str(r.document_id),
                                    document_name=doc_names.get(str(r.document_id), "a deleted document"),
                                    page_start=r.page_start, page_end=r.page_end) for r in i.resources])
            for i in plan.items]
        b = plan.based_on
        return PlanView(plan_id=str(plan.id), course_id=str(plan.course_id), version=plan.version,
                        start_date=b.start_date, end_date=b.end_date, minutes_per_day=b.minutes_per_day,
                        study_days=b.study_days, items=items, rationale=plan.rationale,
                        change_summary=plan.change_summary, wording_source=plan.wording_source,
                        created_at=plan.created_at, today=today)


def _resource_label(ref: ResourceRef, doc_names: dict[str, str]) -> str:
    pages = f"p. {ref.page_start}" if ref.page_start == ref.page_end else f"pp. {ref.page_start}-{ref.page_end}"
    return f"{doc_names.get(str(ref.document_id), 'your notes')}, {pages}"


def _template(slot: scheduler.Slot, topic: str, refs: list[ResourceRef], doc_names: dict[str, str]) -> tuple[str, str]:
    reading = _resource_label(refs[0], doc_names) if refs else "your notes"
    return {
        "read": (f"Understand the key ideas of {topic}.",
                 f"Read {reading} on {topic} and write down the main ideas in your own words."),
        "quiz": (f"Check how well you know {topic}.",
                 f"Take a 5-question quiz on {topic} in Quiz Centre, then read the explanations for anything "
                 "you missed."),
        "review_mistakes": (f"Fix the gaps in {topic}.",
                            f"Go through your wrong answers on {topic} in your quiz history and re-read "
                            f"{reading}."),
        "summarise": (f"Consolidate {topic}.",
                      f"Write a short summary of {topic} from memory, then check it against {reading}."),
        "spaced_review": (f"Keep {topic} fresh.",
                          f"Recall the key points of {topic} without notes for a few minutes, then check {reading}."),
    }[slot.activity_type]