"""Course management: create, edit (including topics) and delete courses."""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from app.container import AppContainer
from app.core.errors import AppError
from app.models.course import Course
from app.schemas.course import CourseInput, parse_topics_text, topics_to_text
from app.security.session import AuthSession

TOPICS_HELP = ("One topic per line. Optionally add a short description after a colon, for example:\n"
               "Graph traversal: BFS, DFS and their uses\nDynamic programming")


def _validation_message(exc: ValidationError) -> str:
    err = exc.errors()[0]
    return f"{'.'.join(str(p) for p in err['loc']) or 'input'}: {err['msg']}"


def _course_form(prefix: str, course: Course | None = None) -> CourseInput | None:
    name = st.text_input("Course name", value=course.name if course else "", max_chars=120, key=f"{prefix}_name")
    col1, col2 = st.columns(2)
    code = col1.text_input("Course code (optional)", value=(course.code or "") if course else "", max_chars=30,
                           key=f"{prefix}_code")
    exam = col2.date_input("Exam date (optional)", value=course.exam_date if course else None, key=f"{prefix}_exam")
    description = st.text_area("Description (optional)", value=course.description if course else "",
                               max_chars=2000, key=f"{prefix}_desc", height=80)
    topics_text = st.text_area("Topics", value=topics_to_text(course.topics) if course else "", help=TOPICS_HELP,
                               key=f"{prefix}_topics", height=140, placeholder=TOPICS_HELP)
    submitted = st.form_submit_button("Save changes" if course else "Create course", type="primary")
    if not submitted:
        return None
    try:
        return CourseInput(name=name, code=code, description=description, exam_date=exam,
                           topics=parse_topics_text(topics_text))
    except ValidationError as exc:
        st.error(_validation_message(exc))
        return None


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Courses")
    st.caption("Topics are used to tag your lecture notes, organise quizzes and track your progress per topic.")
    if flash := st.session_state.pop("courses_flash", None):
        st.success(flash)

    with st.expander("➕ Create a course", expanded=not container.repos.courses.list(session.user_id)), \
            st.form("create_course", clear_on_submit=True):
        data = _course_form("new")
        if data is not None:
            try:
                course = container.courses.create(session.user_id, data)
            except AppError as exc:
                st.error(exc.user_message)
            else:
                st.session_state["selected_course"] = str(course.id)
                st.session_state["courses_flash"] = f"Created “{course.name}” with {len(course.topics)} topics."
                st.rerun()

    courses = container.repos.courses.list(session.user_id)
    if not courses:
        st.info("You have no courses yet. Create one above, then upload lecture notes on the Documents page.")
        return

    for course in courses:
        documents = container.repos.documents.list_for_course(session.user_id, course.id)
        label = f"**{course.name}**" + (f" · {course.code}" if course.code else "")
        with st.expander(f"{label} — {len(course.topics)} topics, {len(documents)} documents"):
            if course.exam_date:
                st.caption(f"Exam date: {course.exam_date.isoformat()}")
            if course.topics:
                st.write(" · ".join(t.name for t in course.topics))
            with st.form(f"edit_{course.id}"):
                data = _course_form(f"edit_{course.id}", course)
                if data is not None:
                    try:
                        with st.spinner("Saving and re-tagging your notes…"):
                            container.courses.update(session.user_id, str(course.id), data)
                    except AppError as exc:
                        st.error(exc.user_message)
                    else:
                        st.session_state["courses_flash"] = f"Saved “{data.name}”."
                        st.rerun()
            confirm = st.checkbox("I understand this deletes the course and all its documents",
                                  key=f"confirm_del_{course.id}")
            if st.button("Delete course", key=f"del_{course.id}", disabled=not confirm):
                try:
                    container.courses.delete(session.user_id, str(course.id))
                except AppError as exc:
                    st.error(exc.user_message)
                else:
                    if st.session_state.get("selected_course") == str(course.id):
                        st.session_state.pop("selected_course")
                    st.session_state["courses_flash"] = f"Deleted “{course.name}”."
                    st.rerun()