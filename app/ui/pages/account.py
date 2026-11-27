"""Profile, study preferences and learning goals."""

from __future__ import annotations

from zoneinfo import available_timezones

import streamlit as st
from pydantic import ValidationError

from app.container import AppContainer
from app.core.errors import AppError
from app.models.user import LearningGoal, StudyPreferences
from app.security.session import AuthSession

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_data
def _timezones() -> list[str]:
    return sorted(available_timezones())


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Account")
    profile = container.users.get_profile(session.user_id)

    st.subheader("Profile and study time")
    st.caption("The study planner uses these limits when it schedules revision.")
    zones = _timezones()
    with st.form("profile_form"):
        name = st.text_input("Display name", value=profile.display_name, max_chars=80)
        prefs = profile.preferences
        col1, col2 = st.columns(2)
        weekly = col1.number_input("Study minutes per week", min_value=0, max_value=10080, step=30,
                                   value=prefs.weekly_minutes)
        daily = col2.number_input("Maximum minutes per day", min_value=15, max_value=480, step=15,
                                  value=prefs.max_daily_minutes)
        days = st.multiselect("Study days", DAYS, default=[DAYS[d] for d in prefs.study_days])
        tz = st.selectbox("Time zone", zones, index=zones.index(prefs.timezone) if prefs.timezone in zones else 0)
        if st.form_submit_button("Save profile", type="primary"):
            try:
                new_prefs = StudyPreferences(weekly_minutes=int(weekly), max_daily_minutes=int(daily),
                                             study_days=[DAYS.index(d) for d in days], timezone=tz)
                container.users.update_profile(session.user_id, display_name=name, preferences=new_prefs)
            except ValidationError as exc:
                st.error(exc.errors()[0]["msg"])
            except AppError as exc:
                st.error(exc.user_message)
            else:
                st.success("Profile saved.")

    st.subheader("Learning goals")
    goals = list(profile.learning_goals)
    if not goals:
        st.info("No goals yet. Goals such as “Pass the mid-term on 12 March” help the planner prioritise.")
    for goal in goals:
        col_text, col_btn = st.columns([5, 1])
        when = f" — by {goal.target_date.isoformat()}" if goal.target_date else ""
        col_text.write(f"• {goal.text}{when}")
        if col_btn.button("Remove", key=f"rm_{goal.goal_id}"):
            container.users.set_learning_goals(session.user_id, [g for g in goals if g.goal_id != goal.goal_id])
            st.rerun()

    with st.form("goal_form", clear_on_submit=True):
        text = st.text_input("New goal", max_chars=300)
        has_date = st.checkbox("Set a target date")
        target = st.date_input("Target date", value=None)
        if st.form_submit_button("Add goal"):
            try:
                goal = LearningGoal(text=text.strip(), target_date=target if has_date else None)
                container.users.set_learning_goals(session.user_id, [*goals, goal])
            except ValidationError as exc:
                st.error(exc.errors()[0]["msg"])
            except AppError as exc:
                st.error(exc.user_message)
            else:
                st.rerun()