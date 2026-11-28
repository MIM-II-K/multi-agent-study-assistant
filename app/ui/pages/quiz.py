"""Quiz Centre: generate a quiz from your notes, take it, review graded feedback, and see past quizzes."""

from __future__ import annotations

import streamlit as st

from app.container import AppContainer
from app.core.errors import AppError
from app.models.quiz import QuizDifficulty
from app.schemas.quiz import GradingResult, QuizView
from app.security.session import AuthSession
from app.ui.pages.documents import course_picker

SITTING = "quiz_sitting"      # {"quiz_id", "attempt_no", "started_at", "course_id"} while a quiz is being taken
RESULT = "quiz_result"        # attempt id whose feedback is shown
FLASH = "quiz_flash"          # [(kind, message)] shown once on the next run
DIFFICULTIES: list[QuizDifficulty] = ["easy", "medium", "hard", "mixed"]


def _flash(kind: str, message: str) -> None:
    st.session_state.setdefault(FLASH, []).append((kind, message))


def _start(container: AppContainer, quiz_id: str, attempt_no: int, course_id: str) -> None:
    st.session_state.pop(RESULT, None)
    st.session_state[SITTING] = {"quiz_id": quiz_id, "attempt_no": attempt_no, "course_id": course_id,
                                 "started_at": container.clock.now()}


# -- generate ------------------------------------------------------------------------------------
def _generator(container: AppContainer, session: AuthSession, course_id: str, topics: dict[str, str]) -> None:
    st.subheader("New quiz")
    with st.form("quiz_generate"):
        topic_ids = st.multiselect("Topics", list(topics), default=list(topics), format_func=topics.get)
        left, right = st.columns(2)
        difficulty = left.selectbox("Difficulty", DIFFICULTIES, index=1, format_func=str.capitalize)
        count = right.slider("Questions", min_value=3, max_value=15, value=5)
        submitted = st.form_submit_button("Generate quiz", type="primary")
    st.caption("Questions are written from your indexed notes for the chosen topics. Generating a quiz uses one "
               "request to the AI service (two if some questions fail the quality checks); grading uses none.")
    if not submitted:
        return
    if not topic_ids:
        st.error("Choose at least one topic.")
        return
    with st.spinner("Writing questions from your notes…"):
        response = container.quiz.generate(session.user_id, course_id, topic_ids=topic_ids, difficulty=difficulty,
                                           question_count=count)
    if response.status == "error" or not isinstance(response.result, QuizView):
        st.error(response.error.message if response.error else "The quiz could not be generated.")
        return
    for warning in response.warnings:
        _flash("warning", warning)
    _start(container, response.result.quiz_id, 1, course_id)
    st.rerun()


# -- take ----------------------------------------------------------------------------------------
def _take(container: AppContainer, session: AuthSession, sitting: dict, topics: dict[str, str]) -> None:
    try:
        quiz = container.quiz.get_quiz(session.user_id, sitting["quiz_id"])
    except AppError as exc:
        st.session_state.pop(SITTING, None)
        st.error(exc.user_message)
        return
    attempt_no = sitting["attempt_no"]
    title = f"Quiz · {len(quiz.questions)} questions · {quiz.difficulty}"
    st.subheader(title if attempt_no == 1 else f"{title} · retake (attempt {attempt_no})")
    answers: dict[str, str | None] = {}
    with st.form(f"quiz_take_{quiz.quiz_id}_{attempt_no}"):
        for number, q in enumerate(quiz.questions, start=1):
            st.markdown(f"**{number}. {q.stem}**")
            st.caption(f"{topics.get(q.topic_id, q.topic_id)} · {q.difficulty}")
            texts = {o.key: o.text for o in q.options}
            answers[q.question_id] = st.radio(
                f"Answer to question {number}", list(texts), index=None, label_visibility="collapsed",
                format_func=lambda key, texts=texts: f"{key}. {texts[key]}",
                key=f"ans_{quiz.quiz_id}_{attempt_no}_{q.question_id}")
        submitted = st.form_submit_button("Submit answers", type="primary")
    if st.button("Leave this quiz", help="Your answers are not saved. You can take it later from the history."):
        st.session_state.pop(SITTING, None)
        st.rerun()
    if not submitted:
        return
    try:
        response = container.quiz.submit(session.user_id, quiz.quiz_id, answers, started_at=sitting["started_at"],
                                         attempt_no=attempt_no)
    except AppError as exc:
        st.error(exc.user_message)
        return
    if response.status == "error" or not isinstance(response.result, GradingResult):
        if response.error and response.error.code == "conflict":
            st.session_state.pop(SITTING, None)
        st.error(response.error.message if response.error else "The answers could not be graded.")
        return
    st.session_state.pop(SITTING, None)
    st.session_state[RESULT] = response.result.attempt_id
    st.rerun()


# -- results -------------------------------------------------------------------------------------
def _results(container: AppContainer, session: AuthSession, attempt_id: str, topics: dict[str, str],
             course_id: str) -> None:
    try:
        result = container.quiz.result(session.user_id, attempt_id)
    except AppError as exc:
        st.session_state.pop(RESULT, None)
        st.error(exc.user_message)
        return
    st.subheader(f"Results · attempt {result.attempt_no}")
    score, percent, skipped = st.columns(3)
    score.metric("Score", f"{result.correct} / {result.total}")
    percent.metric("Percent", f"{result.percent:.0f}%")
    skipped.metric("Skipped", result.skipped)
    st.markdown("**By topic:** " + " · ".join(
        f"{topics.get(t.topic_id, t.topic_id)} {t.correct}/{t.total}" for t in result.by_topic))

    for number, f in enumerate(result.feedback, start=1):
        icon = "✅" if f.is_correct else ("⏭️" if f.selected_key is None else "❌")
        with st.container(border=True):
            st.markdown(f"{icon} **{number}. {f.stem}**")
            for o in f.options:
                marks = []
                if o.key == f.correct_key:
                    marks.append("correct answer")
                if o.key == f.selected_key:
                    marks.append("your answer")
                line = f"{o.key}. {o.text}" + (f" — *{', '.join(marks)}*" if marks else "")
                st.markdown(f"**{line}**" if o.key == f.correct_key else line)
            st.markdown(f"**Why:** {f.explanation}")
            if not f.is_correct and f.selected_rationale:
                st.markdown(f"**About your answer:** {f.selected_rationale}")
            if f.sources:
                with st.expander(f"Sources ({len(f.sources)})"):
                    for s in f.sources:
                        st.markdown(f"**{s.document_name}, {s.pages_label}**")
                        st.caption(s.excerpt + ("…" if len(s.excerpt) >= 600 else ""))

    retake, back = st.columns(2)
    if retake.button("Retake this quiz", use_container_width=True):
        _start(container, result.quiz_id, container.quiz.next_attempt_no(session.user_id, result.quiz_id), course_id)
        st.rerun()
    if back.button("Back to Quiz Centre", use_container_width=True):
        st.session_state.pop(RESULT, None)
        st.rerun()


# -- history -------------------------------------------------------------------------------------
def _history(container: AppContainer, session: AuthSession, course_id: str, topics: dict[str, str]) -> None:
    items = container.quiz.history(session.user_id, course_id)
    st.subheader("Your quizzes")
    if not items:
        st.caption("No quizzes in this course yet.")
        return
    for item in items:
        quiz, latest = item.quiz, item.latest
        with st.container(border=True):
            info, score, actions = st.columns([4, 2, 2])
            when = f"{quiz.created_at:%Y-%m-%d %H:%M} UTC · " if quiz.created_at else ""
            info.markdown(f"**{when}{len(quiz.questions)} questions** · {quiz.difficulty}")
            info.caption(", ".join(topics.get(t, t) for t in quiz.topic_ids))
            if latest:
                score.metric("Latest", f"{latest.percent:.0f}%", help=f"{len(item.attempts)} attempt(s)")
                if actions.button("Review", key=f"review_{quiz.quiz_id}", use_container_width=True):
                    st.session_state[RESULT] = latest.attempt_id
                    st.rerun()
            else:
                score.caption("Not taken yet")
            label = "Retake" if latest else "Take"
            if actions.button(label, key=f"take_{quiz.quiz_id}", use_container_width=True):
                _start(container, quiz.quiz_id, container.quiz.next_attempt_no(session.user_id, quiz.quiz_id),
                       course_id)
                st.rerun()


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Quiz Centre")
    course_id = course_picker(container, session)
    if course_id is None:
        return
    for kind, message in st.session_state.pop(FLASH, []):
        getattr(st, kind)(message)

    course = container.courses.get(session.user_id, course_id)
    topics = {t.topic_id: t.name for t in course.topics}
    sitting = st.session_state.get(SITTING)
    if sitting and sitting["course_id"] == course_id:
        _take(container, session, sitting, topics)
        return
    if attempt_id := st.session_state.get(RESULT):
        _results(container, session, attempt_id, topics, course_id)
        return

    indexed = [d for d in container.repos.documents.list_for_course(session.user_id, course_id)
               if d.status == "indexed"]
    if not topics:
        st.info("Add topics to this course on the **Courses** page first: every question is tagged with a topic, "
                "which is how your progress is tracked.")
    elif not indexed:
        st.info("Upload and index at least one PDF for this course on the **Documents** page, then generate a quiz.")
    else:
        _generator(container, session, course_id, topics)
    _history(container, session, course_id, topics)