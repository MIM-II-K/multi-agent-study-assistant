"""Study plan: a dated revision plan built from your progress, your available time and your exam date."""

from __future__ import annotations

from datetime import date

import streamlit as st

from app.container import AppContainer
from app.models.course import Course
from app.models.study_plan import ItemStatus
from app.schemas.plan import PlanItemView, PlanView
from app.schemas.workflow import WorkflowResponse
from app.security.session import AuthSession
from app.ui.pages.documents import course_picker

FLASH = "plan_flash"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ACTIVITY = {"read": "📖 Read", "quiz": "📝 Quiz", "review_mistakes": "🔁 Review mistakes",
            "summarise": "✍️ Summarise", "spaced_review": "🧠 Quick review"}
PRIORITY = {"high": "🔴 high", "medium": "🟡 medium", "low": "🟢 low"}
STATUSES: list[ItemStatus] = ["not_started", "in_progress", "done", "skipped"]
STATUS_LABEL = {"not_started": "Not started", "in_progress": "In progress", "done": "Done", "skipped": "Skipped"}


def _handle(response: WorkflowResponse, success: str) -> bool:
    messages = [("warning", w) for w in response.warnings]
    if response.status == "error":
        st.session_state[FLASH] = [*messages, ("error", response.error.message if response.error
                                                else "The plan could not be made.")]
        return False
    st.session_state[FLASH] = [("success", success), *messages]
    return True


# -- create --------------------------------------------------------------------------------------
def _create_form(container: AppContainer, session: AuthSession, course: Course, key: str) -> None:
    prefs = container.users.get_profile(session.user_id).preferences
    today = container.plans.today(session.user_id)
    with st.form(f"plan_create_{key}"):
        start_col, length_col, minutes_col = st.columns(3)
        start = start_col.date_input("Start", value=today, min_value=today)
        days = length_col.selectbox("Length", [7, 14, 21, 28], index=1, format_func=lambda d: f"{d} days")
        minutes = minutes_col.number_input("Minutes per day", min_value=15, max_value=480, step=15,
                                           value=prefs.max_daily_minutes)
        study_days = st.multiselect("Study days", list(range(7)), default=prefs.study_days,
                                    format_func=WEEKDAYS.__getitem__)
        ai_wording = st.checkbox("Write the activities with AI", help="Uses one request to the AI service. The "
                                 "schedule itself is always worked out from your results.")
        if course.exam_date:
            st.caption(f"Exam on {course.exam_date:%d %b %Y}: the plan won't go past it, and the last study days "
                       "before it are quizzes.")
        else:
            st.caption("Tip: add the exam date on the **Courses** page so the plan can work towards it.")
        submitted = st.form_submit_button("Create plan", type="primary")
    if not submitted:
        return
    if not study_days:
        st.error("Choose at least one study day.")
        return
    with st.spinner("Planning your sessions…"):
        response = container.plans.create(session.user_id, str(course.id), start_date=start, days=days,
                                          minutes_per_day=int(minutes), study_days=study_days, ai_wording=ai_wording)
    if _handle(response, "Your study plan is ready."):
        st.session_state.pop(f"plan_new_{course.id}", None)
    st.rerun()


# -- view ----------------------------------------------------------------------------------------
def _item(container: AppContainer, session: AuthSession, plan: PlanView, item: PlanItemView) -> None:
    with st.container(border=True):
        left, right = st.columns([5, 2])
        left.markdown(f"**{item.topic_name}** · {ACTIVITY[item.activity_type]} · {item.estimated_minutes} min · "
                      f"{PRIORITY[item.priority]}")
        left.write(item.activity)
        caption = item.learning_objective
        if item.resources:
            caption += " · " + "; ".join(r.label for r in item.resources)
        left.caption(caption)
        status = right.selectbox("Status", STATUSES, index=STATUSES.index(item.status), format_func=STATUS_LABEL.get,
                                 key=f"status_{plan.plan_id}_{item.item_id}", label_visibility="collapsed")
        if status != item.status:
            container.plans.set_item_status(session.user_id, plan.course_id, plan.plan_id, item.item_id, status)
            st.rerun()


def _day(container: AppContainer, session: AuthSession, plan: PlanView, day: date, items: list[PlanItemView]) -> None:
    minutes = sum(i.estimated_minutes for i in items)
    label = "Today" if day == plan.today else f"{day:%A %d %b}"
    st.markdown(f"#### {label} · {minutes} min")
    for item in items:
        _item(container, session, plan, item)


def _plan(container: AppContainer, session: AuthSession, plan: PlanView) -> None:
    done = sum(i.status == "done" for i in plan.items)
    st.caption(f"Version {plan.version} · {plan.start_date:%d %b} to {plan.end_date:%d %b %Y} · "
               f"{plan.minutes_per_day} minutes a day · {', '.join(WEEKDAYS[d][:3] for d in plan.study_days)}")
    st.progress(plan.done_minutes / plan.total_minutes if plan.total_minutes else 0.0,
                text=f"{done} of {len(plan.items)} sessions done · {plan.done_minutes} of {plan.total_minutes} min")
    if plan.change_summary:
        st.info(plan.change_summary)
    with st.expander("Why the time is split this way"):
        for line in plan.rationale:
            st.markdown(f"- {line}")
        st.caption("Activities written by AI." if plan.wording_source == "ai" else "Activities use standard wording.")
    if st.button("Update plan", help="Reschedules your upcoming untouched sessions from your latest quiz results. "
                                     "Sessions you've started, finished or skipped stay as they are. Free."):
        with st.spinner("Rescheduling…"):
            response = container.plans.update(session.user_id, plan.course_id)
        _handle(response, "Your plan has been updated.")
        st.rerun()

    by_day: dict[date, list[PlanItemView]] = {}
    for item in plan.items:
        by_day.setdefault(item.date, []).append(item)
    past = [d for d in by_day if d < plan.today]
    coming = [d for d in sorted(by_day) if d >= plan.today]
    if plan.today not in by_day and plan.start_date <= plan.today:
        st.markdown("#### Today")
        st.caption("Nothing planned today.")
    for day in coming:
        _day(container, session, plan, day, by_day[day])
    if past:
        with st.expander(f"Earlier days ({len(past)})"):
            for day in sorted(past, reverse=True):
                _day(container, session, plan, day, by_day[day])


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Study plan")
    course_id = course_picker(container, session)
    if course_id is None:
        return
    for kind, message in st.session_state.pop(FLASH, []):
        getattr(st, kind)(message)
    course = container.courses.get(session.user_id, course_id)
    if not course.topics:
        st.info("Add topics to this course on the **Courses** page first: the plan is organised by topic.")
        return

    plan = container.plans.active(session.user_id, course_id)
    if plan is None or plan.ended:
        if plan is not None:
            st.info(f"Your last plan ended on {plan.end_date:%d %b %Y}. Create a new one to keep going.")
        else:
            st.caption("The plan is built from your quiz results: weak topics get more time and come back for "
                       "short reviews. Take a quiz or two first for the best plan; untested topics start with "
                       "reading.")
        _create_form(container, session, course, "first")
        return

    _plan(container, session, plan)
    with st.expander("Start a new plan instead"):
        st.caption("Your current plan is kept in the history; the new one replaces it from now on.")
        _create_form(container, session, course, "replace")