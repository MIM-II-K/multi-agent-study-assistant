"""Progress: how you're doing per topic, computed from your quiz attempts, with insights."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.container import AppContainer
from app.schemas.performance import PerformanceReport
from app.schemas.workflow import WorkflowResponse
from app.security.session import AuthSession
from app.ui.pages.documents import course_picker

FLASH = "progress_flash"
STATUS = {"weak": "🔴 Weak", "developing": "🟡 Developing", "strong": "🟢 Strong",
          "insufficient_data": "⚪ Not enough data yet"}
TREND = {"improving": "↗ Improving", "declining": "↘ Declining", "stable": "→ Stable", "insufficient_data": "–"}
KIND_ICON = {"weakness": "🔴", "decline": "↘️", "coverage_gap": "🕳️", "practice_more": "➕", "improvement": "📈",
             "strength": "🟢"}


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{round(value * 100)}%"


def _report(container: AppContainer, session: AuthSession, course_id: str) -> PerformanceReport | None:
    current = container.performance.current(session.user_id, course_id)
    if isinstance(current, PerformanceReport):
        return current
    for warning in current.warnings:
        st.warning(warning)
    if current.status == "error" or not isinstance(current.result, PerformanceReport):
        st.error(current.error.message if current.error else "Your progress could not be calculated.")
        return None
    return current.result


def _ai_button(container: AppContainer, session: AuthSession, course_id: str) -> None:
    if not st.button("Write insights with AI", help="Uses one request to the AI service. The AI only sees the "
                                                    "numbers on this page, and its insights are checked against them."):
        return
    with st.spinner("Writing insights from your results…"):
        response: WorkflowResponse = container.performance.analyse(session.user_id, course_id, generate_insights=True)
    messages = [("warning", w) for w in response.warnings]
    if response.status == "error":
        messages.append(("error", response.error.message if response.error else "The insights could not be written."))
    st.session_state[FLASH] = messages
    st.rerun()


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Progress")
    course_id = course_picker(container, session)
    if course_id is None:
        return
    for kind, message in st.session_state.pop(FLASH, []):
        getattr(st, kind)(message)
    report = _report(container, session, course_id)
    if report is None:
        return
    if report.overall.attempts == 0:
        st.info("Take a quiz on **Quiz Centre** to see your progress here. Each topic is tracked separately.")
        return

    o = report.overall
    quizzes, questions, accuracy, recent = st.columns(4)
    quizzes.metric("Quizzes taken", o.attempts, help=f"Retakes ({o.retakes}) count as practice, not towards these "
                                                     "figures: by then you have seen the answers.")
    questions.metric("Questions", o.questions)
    accuracy.metric("Accuracy", _pct(o.accuracy))
    delta = None
    if o.recent_accuracy is not None and o.accuracy is not None:
        delta = f"{round((o.recent_accuracy - o.accuracy) * 100):+d} pts"
    recent.metric("Last 3 quizzes", _pct(o.recent_accuracy), delta=delta)

    history = container.performance.score_history(session.user_id, course_id)
    if len(history) >= 2:
        st.line_chart(pd.DataFrame({"Score (%)": [p.percent for p in history]},
                                   index=pd.Index([p.submitted_at for p in history], name="Submitted")))

    st.subheader("By topic")
    rows = [{"Topic": t.topic_name, "Status": STATUS[t.status], "Accuracy": _pct(t.accuracy),
             "At least": _pct(t.lower_bound), "Recent": _pct(t.recent_accuracy), "Questions": t.questions,
             "Trend": TREND[t.trend],
             "Last practised": f"{t.last_practised_at:%Y-%m-%d}" if t.last_practised_at else "never"}
            for t in report.topics]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("“At least” is a cautious estimate: with this many questions, your true accuracy is very likely at "
               "least this high. A topic is weak below 50% and strong from 75%, once it has 5 or more questions.")

    st.subheader("Insights")
    for insight in report.insights:
        st.markdown(f"{KIND_ICON.get(insight.kind, '•')} {insight.text}")
    if not report.insights:
        st.caption("No insights yet.")
    st.caption("Written by AI from the numbers above and checked against them." if report.insights_source == "ai"
               else "Generated from your results.")
    _ai_button(container, session, course_id)
    st.caption(f"Calculated {report.computed_at:%Y-%m-%d %H:%M} UTC · method {report.algorithm_version}")