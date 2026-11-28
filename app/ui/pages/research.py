"""Research Assistant: chat with your course materials, with citations to document and page."""

from __future__ import annotations

import streamlit as st

from app.container import AppContainer
from app.core.errors import AppError
from app.models.conversation import Message
from app.security.session import AuthSession
from app.ui.pages.documents import course_picker

STATUS_BADGE = {
    "grounded": ("✅", "Answered from your notes"),
    "partially_grounded": ("🟡", "Partly answered by your notes"),
    "not_found": ("🔍", "Not found in your notes"),
    "general_knowledge": ("🌐", "General knowledge, not from your notes"),
    "error": ("⚠️", "Something went wrong"),
}


def _render_message(message: Message) -> None:
    with st.chat_message(message.role):
        if message.role == "assistant" and message.answer_status:
            icon, label = STATUS_BADGE.get(message.answer_status, ("", message.answer_status))
            st.caption(f"{icon} {label}")
        st.markdown(message.content)
        if message.citations:
            with st.expander(f"Sources ({len(message.citations)})"):
                for c in message.citations:
                    pages = f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}-{c.page_end}"
                    st.markdown(f"**[{c.source_id or '?'}] {c.document_name or 'Document'}, {pages}**")
                    if c.excerpt:
                        st.caption(c.excerpt + ("…" if len(c.excerpt) >= 600 else ""))


def _sidebar(container: AppContainer, session: AuthSession, course_id: str) -> str | None:
    if st.button("➕ New conversation", use_container_width=True):
        st.session_state.pop("conversation_id", None)
        st.rerun()
    conversations = container.research.list_conversations(session.user_id, course_id)
    current = st.session_state.get("conversation_id")
    if current and current not in {str(c.id) for c in conversations}:
        current = None  # switched course, or the conversation is gone
        st.session_state.pop("conversation_id", None)
    if conversations:
        st.caption("Recent conversations")
    for conv in conversations[:20]:
        label = ("▸ " if str(conv.id) == current else "") + conv.title
        if st.button(label, key=f"conv_{conv.id}", use_container_width=True):
            st.session_state["conversation_id"] = str(conv.id)
            st.rerun()
    return current


def render(container: AppContainer, session: AuthSession) -> None:
    st.title("Research Assistant")
    course_id = course_picker(container, session)
    if course_id is None:
        return
    documents = [d for d in container.repos.documents.list_for_course(session.user_id, course_id)
                 if d.status == "indexed"]
    if not documents:
        st.info("Upload and index at least one PDF for this course on the **Documents** page, then ask questions here.")
        return

    left, right = st.columns([1, 3], gap="large")
    with left:
        conversation_id = _sidebar(container, session, course_id)
        with st.expander("Options"):
            names = {str(d.id): d.original_filename for d in documents}
            selected = st.multiselect("Only search these documents", list(names), format_func=names.get,
                                      key="doc_filter", help="Leave empty to search all indexed documents.")
            general = st.toggle("Allow general knowledge", key="allow_general",
                                help="If nothing relevant is found in your notes, answer from general knowledge. "
                                     "Such answers are clearly labelled and have no citations.")

    with right:
        if conversation_id:
            conversation = container.research.get_conversation(session.user_id, conversation_id)
            for message in conversation.messages:
                _render_message(message)
        else:
            st.caption(f"Ask anything about the {len(documents)} indexed document(s) in this course. "
                       "Answers cite the document and page they come from.")
        if error := st.session_state.pop("research_error", None):
            st.error(error)

    question = st.chat_input("Ask a question about your course materials")
    if question:
        with right, st.spinner("Searching your notes and writing an answer…"):
            try:
                result = container.research.ask(session.user_id, course_id, question,
                                                conversation_id=conversation_id, document_ids=selected or None,
                                                allow_general_knowledge=general)
            except AppError as exc:
                st.session_state["research_error"] = exc.user_message
            else:
                st.session_state["conversation_id"] = result.conversation_id
        st.rerun()